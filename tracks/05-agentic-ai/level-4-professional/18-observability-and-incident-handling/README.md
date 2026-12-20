[المحطة السابقة: الصلاحيات والعزل الأمني](../17-permissions-and-sandboxing/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وسجلات التدقيق](../19-governance-and-audit-trails/README.md)

# المحطة 18 — المراقبة والتعامل مع الحوادث (`Observability and Incident Handling`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/18-observability-and-incident-handling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معمارية قياس `OpenTelemetry GenAI` وإشارات شذوذ الوكلاء + `40 د` بناء خط `PIIRedactingSpanProcessor` وكاشف التذبذب وتكلفة الدقيقة وموجات الحقن + `35 د` مفتاح الإيقاف الدائم في `SQLite WAL` وتدرج `DEGRADED_READ_ONLY` ثم `FULL_HALT` + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [الصلاحيات والعزل الأمني (`17`)](../17-permissions-and-sandboxing/README.md) · [تقييم وتتبع مسارات الوكلاء (`13`)](../../level-3-advanced/13-agent-evaluation-and-tracing/README.md) |
| **الحزم الفعلية** | `opentelemetry-sdk>=1.28`، `pydantic>=2.9`، `numpy>=1.26`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/observability_killswitch.py`](examples/observability_killswitch.py) · [`assignment.md`](assignment.md) · [`tests/test_observability_killswitch_checkpoint.py`](tests/test_observability_killswitch_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الوكلاء الإنتاجية لا تكفي لوحات الخوادم التقليدية التي تراقب رموز `HTTP 500` أو استهلاك المعالج؛ فقد يُرجع الوكيل استجابة `200 OK` طوال الساعة بينما يدور في حلقة تذبذب صامتة بين أداتين (`search_kb -> fetch_ticket -> search_kb -> fetch_ticket`)، أو يحرق ميزانية التشغيل بمعدل متسارع في الدقيقة، أو يتعرض لموجة هجمات حقن أوامر (`Prompt Injection Surge`) محجوبة جزئياً.

تنهار ثلاث ممارسات شائعة فور الانتقال إلى حركة مرور حية:

1. **مفتاح إيقاف محفوظ في الذاكرة فقط (`In-Memory Kill-Switch`):** إعادة تشغيل الحاوية أو تدوير العقدة يمسح حالة الإيقاف الطارئ، فيعود الوكيل المعطّل إلى تنفيذ عمليات الكتابة الآلية تلقائياً أثناء استمرار الحادث.
2. **التصدير الخام لبيانات التتبع دون تنقيح مسبق (`Unredacted Telemetry`):** إرسال خصائص `OpenTelemetry` مباشرةً إلى الخلفية قد يسرّب عناوين البريد الإلكتروني وأرقام الجوال والهوية الوطنية والآيبان ومفاتيح `API` (`sk-proj-` و`sk-ant-` و`ghp_` و`hf_`) إلى مخازن السجلات.
3. **إيقاف كلي فجائي دون وضع متدهور للقراءة فقط (`All-or-Nothing Shutdown`):** عند ارتفاع الكمون المئوي `p95` وحده دون خطر أمني أو حلقة منفلتة، فإن إيقاف عمليات الكتابة (`DEGRADED_READ_ONLY`) مع إبقاء القراءة الآمنة يحمي سلامة البيانات دون قطع الخدمة بالكامل.

الحل الإنتاجي المعتمد في [`examples/observability_killswitch.py`](examples/observability_killswitch.py) يبني **وحدة مراقبة الوكلاء ومفتاح الإيقاف الدائم**:

1. **خط قياس حقيقي عبر `opentelemetry-sdk` ومعيار `gen_ai.*`:** استخدام `TracerProvider` و`SimpleSpanProcessor` و`InMemorySpanExporter` مع مصدر مخصص `JsonlSpanExporter` يكتب المقاطع المنقّحة إلى ملف `.jsonl`، مسبوقاً بمعالج `PIIRedactingSpanProcessor` يحجب البيانات الحساسة والأسرار بحدود آمنة للست عشري لا تُتلف معرّفات `trace_id` أو بصمات `SHA-256`.
2. **محلل شذوذ متعدد الإشارات (`AgentTelemetryAnalyzer`):** يستهلك كائنات `ReadableSpan` الحقيقية ويكشف تذبذب الأدوات (`A -> B -> A -> B` و`A -> A -> A`)، وارتفاع تكلفة الدقيقة عبر ساعة رتيبة قابلة للحقن (`clock: Callable[[], float] = time.monotonic`) دون أي انتظار زمني (`time.sleep`)، وموجات حجب الحقن (`gen_ai.agent.injection_blocked`)، ونسبة الأخطاء، وشرائح `p50`/`p95` للكمون وعدد الخطوات عبر `numpy.percentile`.
3. **مفتاح إيقاف دائم في `SQLite` بوضع `WAL` (`PersistentKillSwitchStore`):** يحفظ حالة التشغيل (`NORMAL` ثم `DEGRADED_READ_ONLY` ثم `FULL_HALT`) وسجل تدقيق التحولات على القرص فتبقى الحالة صامدة بعد إعادة تشغيل العملية، مع تقييد الكتابة في الوضع المتدهور وإبقاء القراءة الآمنة، واشتراط معرّف مشغّل بشري (`operator_id`) لإعادة التعافي.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد المراقبة والحوادث | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **معيار التتبع والتصدير** | `opentelemetry-sdk` مع معيار `gen_ai.*` ومصدر `OTLP` أو `JSONL` مسبوقاً بمعالج `PIIRedactingSpanProcessor` | دمج التصدير المباشر مع `Langfuse` لتتبع الموجهات والدرجات على مستوى المحادثات | طباعة حمولات الأدوات الخام في `stdout` أو تصديرها قبل تنقيح الأسرار والهويات |
| **تخزين حالة `Kill-Switch`** | مخزن دائم مشترك (`SQLite WAL` للعقد المفردة أو `Redis`/`Postgres` للأساطيل الموزعة) مع جدول تدقيق تحولات | أعلام الميزات المدارة (`Feature Flags`) عند وجود منصة تشغيل مركزية متعددة المناطق | متغير منطقي في الذاكرة يتبخر عند أول إعادة تشغيل للحاوية |
| **سياسة التدرج في الاستجابة** | تصعيد متدرج أحادي الاتجاه (`NORMAL -> DEGRADED_READ_ONLY -> FULL_HALT`) مع استعادة بشرية موثقة بمعرّف `operator_id` | تقييد `max_steps` ديناميكياً قبل دخول `DEGRADED_READ_ONLY` للأنظمة غير المالية | إعادة الفتح التلقائي للوكيل بعد `SEV1` دون تحقق بشري من إصلاح السبب الجذري |
| **قياس التذبذب وتكلفة الدقيقة** | فحص تسلسل الأدوات لكل `run_id` + نافذة انزلاقية بساعة رتيبة + `numpy.percentile` لشرائح `p50`/`p95` | محركات كشف شذوذ سلوكي (`Evidently`) لرصد الانحراف الدلالي طويل المدى | الاكتفاء بمعدل أخطاء `HTTP` أو متوسط زمن الاستجابة الذي يُخفي ذيول `p95` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تعتمد على `SQLite WAL` المحلي وحده كمفتاح إيقاف مركزي إذا كان أسطول الوكلاء يعمل عبر عشرات الحاويات الموزعة على عدة عقد لا تتشارك نظام ملفات واحداً؛ في تلك الحالة استبدل طبقة التخزين بمخزن حالة مشترك عالي الإتاحة (`Redis` مع استمرارية أو `PostgreSQL`) مع الحفاظ على نفس واجهة `authorize_tool_execution()` ونفس منطق التدرج. كما لا داعي لتعقيد التدرج الثلاثي في مهام دُفعية غير متصلة بالإنترنت تملك أذونات قراءة فقط ولا تنفذ أي كتابة خارجية.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    APP["Agent Tool Execution"] --> OTEL["OpenTelemetry TracerProvider<br/>gen_ai.* Semantic Conventions"]
    OTEL --> RED["PIIRedactingSpanProcessor<br/>Hex-Safe Redaction Before Export"]
    RED --> MEM["InMemorySpanExporter"]
    RED --> JSONL["JsonlSpanExporter (.jsonl)"]
    MEM --> AN["AgentTelemetryAnalyzer<br/>Oscillation · Cost/Min · Injection · p95"]
    AN --> DEC{"Severity Classification"}
    DEC -- "HEALTHY" --> NORM["NORMAL<br/>Reads + Writes Allowed"]
    DEC -- "SEV2 (p95 Latency / Steps)" --> DEG["DEGRADED_READ_ONLY<br/>Block Writes · Allow Read Fallback"]
    DEC -- "SEV1 (Oscillation / Cost / Injection / Error)" --> HALT["FULL_HALT<br/>Block All -> Static Fallback + Export JSON"]
    DEG & HALT --> DB["SQLite WAL PersistentKillSwitchStore<br/>Survives Restart + Audit Table"]
    DB --> REC["Human-Verified Reset<br/>reset_mode(NORMAL, operator_id, reason)"]
```

### معادلات نافذة معدل الحرق المالي وشرائح الكمون `p95`

1. **معدل الإنفاق في الدقيقة عبر النافذة الانزلاقية (`Sliding-Window Burn Rate`):**
   بافتراض ساعة رتيبة حالية $t$ ونافذة مراقبة طولها $W$ ثانية (افتراضياً $W = 60\text{s}$)، تُجمع تكاليف المقاطع الواقعة داخل النافذة $[t - W,\, t]$ وتُطبع إلى دولار لكل دقيقة:

$$\text{CostPerMin}(t) = \frac{60}{W} \sum_{s \in \mathcal{S},\; t - W \le t_{\text{end}}(s) \le t} c(s)$$

   ويُطلق تنبيه `SEV1` مع انتقال فوري إلى `FULL_HALT` متى تحقق $\text{CostPerMin}(t) > C_{\max}^{\text{min}}$.

2. **ضبط ذيل الكمون ومؤشر الشذوذ المركّب (`p95 SLO` و`Injection Surge`):**
   تُحسب الشريحة المئوية $P_{95}$ لزمن المقاطع $\mathcal{L} = \{L_1, \dots, L_n\}$ وعدد خطوات كل تشغيل عبر `numpy.percentile`، بينما تُحسب نسبتا الأخطاء وحجب الحقن كما يلي:

$$R_{\text{err}} = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}[\text{status}_i = \text{ERROR}], \qquad R_{\text{inj}} = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}[\text{injection\_blocked}_i = \text{True}]$$

   فيُفعَّل `SEV2 -> DEGRADED_READ_ONLY` عند تجاوز $P_{95}(\mathcal{L}) > L_{\text{SLO}}$ أو $P_{95}(\text{steps}) > K_{\text{SLO}}$ فقط، بينما يُصعَّد الحادث فوراً إلى `SEV1 -> FULL_HALT` عند أي تذبذب أدوات (`A->B->A->B` أو `A->A->A`) أو تجاوز معدل الحرق المالي أو موجة حجب الحقن أو سقف الأخطاء.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في القياسات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تذبذب الأدوات الصامت (`Tool Oscillation`)** | ارتفاع عدد الخطوات والفاتورة مع عودة `HTTP 200` دون أخطاء | تعارض وصف أداتين يجعل النموذج يتنقل بينهما `A -> B -> A -> B` | رصد التسلسل لكل `gen_ai.agent.run_id` عبر `detect_tool_oscillation()` وتصعيده إلى `SEV1` وإيقاف `FULL_HALT` |
| **2. تصفير مفتاح الإيقاف بعد إعادة التشغيل** | عودة تنفيذ عمليات الكتابة بعد `30` ثانية من حادث `SEV1` | تخزين حالة الإيقاف في متغير ذاكرة داخل العملية | نقل الحالة إلى `PersistentKillSwitchStore` بوضع `SQLite WAL` مع تحقق إعادة التحميل في الاختبارات |
| **3. تسريب الأسرار والهويات في مقاطع التتبع** | ظهور مفاتيح `sk-proj-` أو أرقام هوية وطنية داخل `.jsonl` | التصدير المباشر من `TracerProvider` دون معالج تنقيح مسبق | وضع `PIIRedactingSpanProcessor` قبل جميع المصدّرات بحدود آمنة للست عشري تحافظ على `trace_id` |
| **4. استنزاف الميزانية خلال ثوانٍ قبل التنبيه اليومي** | نفاد رصيد اليوم خلال دقيقتين من نشر موجه جديد | الاعتماد على تنبيهات الفوترة اليومية أو الساعية فقط | حساب `cost_per_min_usd` عبر نافذة انزلاقية قصيرة (`60s`) وربطها بمفتاح الإيقاف التلقائي |
| **5. إسقاط الخدمة بالكامل بسبب بطء أداة واحدة** | تعذر الاستعلامات المقروءة البسيطة أثناء ارتفاع `p95` | وجود وضعين فقط (`NORMAL` و`FULL_HALT`) دون تدرج وسطي | تفعيل وضع `DEGRADED_READ_ONLY` لإيقاف الكتابة الحرجة مع استمرار القراءة الآمنة |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/observability_killswitch.py`](examples/observability_killswitch.py) دورة حياة كاملة باستخدام `opentelemetry-sdk` ومخزن `SQLite WAL` مؤقت: نافذة صحية (`NORMAL`)، ثم تدهور `SEV2` يمنع الكتابة ويسمح بالقراءة (`DEGRADED_READ_ONLY`)، ثم حادث `SEV1` متعدد الإشارات يفعّل `FULL_HALT`، ثم التحقق من صمود الحالة عبر نسخة جديدة من المخزن، وأخيراً تعافٍ بشري موثق بمعرّف `operator_id` وتصدير تقرير الحادث بصيغة `JSON`.

```bash
# تشغيل خط المراقبة ومفتاح الإيقاف الدائم وتصدير تقرير الحادث
PYTHONDONTWRITEBYTECODE=1 python3 examples/observability_killswitch.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_observability_killswitch_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية `OpenTelemetry GenAI` وإشارات شذوذ الوكلاء (30 دقيقة):** فهم معيار `gen_ai.*` ومعادلة معدل الحرق الانزلاقي وتصنيف `SEV1`/`SEV2`.
2. **بناء خط التنقيح المسبق وكاشف التذبذب والحقن (40 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص `PIIRedactingSpanProcessor` و`AgentTelemetryAnalyzer` على مقاطع `ReadableSpan` حقيقية.
3. **مفتاح الإيقاف الدائم في `SQLite WAL` ووضع القراءة فقط (35 دقيقة):** اختبار صمود `DEGRADED_READ_ONLY` و`FULL_HALT` عبر إعادة تشغيل المخزن والتعافي البشري الموثق.
4. **واجب إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Google SRE Book — Managing Incidents](https://sre.google/sre-book/managing-incidents/) — منهجية قيادة الحوادث وتصنيف الأولويات `SEV1`/`SEV2` وكتابة أدلة الاستجابة (`Runbooks`).
- [OpenTelemetry Python SDK Documentation](https://opentelemetry.io/docs/languages/python/) — التوثيق الرسمي لبناء `TracerProvider` و`SpanProcessor` والمصدّرات المخصصة في بايثون.
- [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) — المعيار القياسي لخصائص تتبع النماذج والوكلاء `gen_ai.*` واستهلاك الرموز والأدوات.
- [Langfuse — Open-Source Agent Observability Docs](https://langfuse.com/docs) — تتبع مسارات الوكلاء الإنتاجية وتحليل التكاليف والحوادث على مستوى الجلسات.
- [Evidently AI — LLM Evaluation & Monitoring Docs](https://docs.evidentlyai.com/introduction) — مراقبة جودة النماذج اللغوية ورصد الانحراف التشغيلي والتنبيه المبكر.
- [SQLite Write-Ahead Logging (`WAL`) Specification](https://www.sqlite.org/wal.html) — خصائص الاستمرارية والقراءة المتزامنة في وضع `journal_mode=WAL` لتخزين حالة التحكم.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — أمن أدوات الوكلاء وعزل الصلاحيات وحماية المسارات الإنتاجية أثناء الحوادث.
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — تشخيص إخفاق الوكلاء والحلقات الخاطئة وتصميم آليات الإيقاف الاحترازي.

[المحطة السابقة: الصلاحيات والعزل الأمني](../17-permissions-and-sandboxing/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وسجلات التدقيق](../19-governance-and-audit-trails/README.md)
