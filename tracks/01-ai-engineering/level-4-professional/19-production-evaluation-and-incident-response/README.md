[المحطة السابقة: الحوكمة وتحسين التكلفة](../18-governance-and-cost-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-production-ai-service-monitoring/README.md)

# التقييم الإنتاجي والاستجابة للحوادث (`Production Evaluation & Incident Response`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/19-production-evaluation-and-incident-response/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` التقييم الإنتاجي المستمر وتصنيف `SEV1/SEV2` + `45 د` تطبيق مختبر `OpenTelemetry` في Colab + `30 د` تفعيل التراجع الحتمي وتصدير حالات تراجع منقّحة `PDPL` + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | الحوكمة وتحسين التكلفة (`18`) |
| **الحزم الفعلية** | `opentelemetry-sdk`، `pydantic`، `numpy`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/incident_monitor_and_runbook.py`](examples/incident_monitor_and_runbook.py) · [`examples/fixtures/otel_prod_traces.jsonl`](examples/fixtures/otel_prod_traces.jsonl) · [`assignment.md`](assignment.md) · [`tests/test_incident_response_checkpoint.py`](tests/test_incident_response_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

اجتياز الاختبارات قبل الإطلاق (`Offline Golden Eval`) لا يحمي نظام الذكاء الاصطناعي من التدهور الصامت بعد النشر: فقد يطلق الفريق نسخة جديدة من الموجّه (`prompt_v2.4-canary`) أو نموذجاً جديداً فيرتفع معدل الاستشهادات المكسورة (`Citation Verifier Failures`)، أو تقفز نسبة الامتناع (`Abstention Spike`) نتيجة تغيّر فهرس الاسترجاع، أو تتعرض الخدمة لموجة حقن أوامر (`Prompt Injection Surge`). والخطأ الأخطر عند وقوع الحادث هو إما التأخر في التراجع (`Rollback`) أو نسخ استعلامات المستخدمين الخام — بما تحويه من مفاتيح `sk-proj-...` وبيانات شخصية سعودية (`PDPL`) — مباشرةً إلى ملفات اختبارات التراجع في المستودع!

تبني هذه المحطة **منظومة تقييم إنتاجي واستجابة آلية للحوادث** متوافقة تماماً مع مخطط آثار `OpenTelemetry GenAI` من المحطة `14` (`otel_genai_jsonl_v1`) عبر أربع ركائز:
1. **استهلاك وإصدار نطاقات `OpenTelemetry GenAI` حقيقية:** يقرأ المحرك آثار `JSONL` الإنتاجية من [`examples/fixtures/otel_prod_traces.jsonl`](examples/fixtures/otel_prod_traces.jsonl) ويوفر أيضاً مُصدراً حياً (`emit_live_otel_prod_spans`) يبني نطاقات حقيقية عبر `opentelemetry-sdk` (`TracerProvider` + `SimpleSpanProcessor` + `InMemorySpanExporter`).
2. **كاشف التقييم اللحظي (`Online-Eval Detector`) بمئينيات `NumPy` الدقيقة:** يحسب بدقة **`TTFT p95`** و**`E2E p95`** (عبر `numpy.percentile(..., method="linear")`)، ومعدل أخطاء `5xx`، و**قفزات الامتناع (`Abstention Spikes`)**، و**موجات فشل مدقق الاستشهادات (`Citation-Verifier Surges`)**، و**معدلات تفعيل حراس الأمان والحقن (`Safety / Injection Rates`)**.
3. **تصنيف `SEV1 / SEV2 / OK` والتراجع الحتمي (`Deterministic Rollback`):** يُصدر قرار `RollbackDecision` آلياً لإرجاع `prompt_version` و`model` المتدهورين إلى آخر نسخة مستقرة (`last_known_good`) فور اختراق عتبات `SEV1` للخطأ أو الاستشهادات.
4. **مُصدّر الحادث إلى حالة اختبار منقّحة (`Sanitized Incident-to-Regression Exporter`):** يحوّل الآثار الفاشلة مباشرةً إلى ملف اختبارات تراجع ذهبية `.jsonl` بعد حجب صارم لجميع الأسرار ذات الشرطات والشرطات السفلية (`sk-...`، `sk-proj-...`، `sk-ant-...`، `ghp_...`، `hf_...`، `Bearer ...`) وبيانات `PDPL` السعودية (الجوال `+9665`/`05`، والآيبان `SA...`، والهوية الوطنية/الإقامة، والبريد الإلكتروني).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إشارات المراقبة الإنتاجية** | **تتبع `OpenTelemetry GenAI` (`otel_genai_jsonl_v1`)** مع سمات الجودة (`citation_valid`، `abstained`، `safety_triggered`) | تقييم عينة عشوائية (`5%–10%`) بنموذج حَكَم (`LLM-as-a-Judge`) غير متزامن للأجوبة المفتوحة | الاكتفاء برموز حالة `HTTP 200` دون قياس صحة الاستشهادات أو قفزات الامتناع |
| **التخفيف الفوري (`SEV1`)** | **تراجع فوري للإعداد والموجّه (`Config/Prompt Rollback`)** خلال `< 60` ثانية عبر سجل إصدارات منفصل عن الكود | تحويل نسبة المرور (`Canary 5% -> 0%`) عبر موجه البوابة عند إطلاق نموذج جديد | ربط نص الموجّه داخل صورة Docker فقط بحيث يتطلب التراجع إعادة بناء كاملة تستغرق `20` دقيقة |
| **التعلم من الحوادث** | **تصدير آلي لحالات الفشل إلى مجموعة تراجع `pytest` منقّحة من `PII` والأسرار** بعد كل حادث | مراجعة أسبوعية لعينات الامتناع العالي وإضافتها لمجموعة التقييم الذهبية | إغلاق الحادث بإعادة تشغيل الحاوية دون تحويل السبب الجذري إلى اختبار يمنع تكراره |
| **التنقيح قبل التصدير** | **حاجز تنقيح مزدوج** يرفض التصدير برمجياً إذا بقي أي نمط سر أو هوية سعودية | توليد استعلامات تركيبية مكافئة للحالات شديدة الحساسية الطبية أو المالية | نسخ استعلامات المستخدمين الخام إلى `git` أو ملفات `fixtures/` داخل المستودع |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفعّل **التراجع التلقائي الكامل (`Automated Rollback`)** دون تدخل بشري على تغييرات تتضمن ترحيل مخطط قاعدة بيانات متجهات غير قابل للعكس أو تعديل بنية الفهرس نفسها؛ لأن التراجع الآلي السريع مخصّص لملفات الإعداد والأوامر (`Prompt Version`) وتوجيه النماذج (`Model Routing`) القابلة للعكس الفوري بلا فقدان حالة. كذلك لا تعتمد على التراجع الآلي على نوافذ تحتوي على أقل من `20–50` طلباً في حركة مرور ضئيلة جداً إلا مع حد أدنى لحجم العينة لتفادي التراجع الكاذب بسبب خطأين عابرين.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    OTEL["OpenTelemetry GenAI Spans<br/>(Live SDK or JSONL Window)"] --> MET["NumPy Online-Eval Engine<br/>TTFT p95 · E2E p95 · Rates"]
    MET --> CLS{"Severity Classifier<br/>SEV1 / SEV2 / OK"}
    CLS -- "OK" --> PASS["Keep Active Release"]
    CLS -- "SEV2" --> TKT["Create SEV2 Ticket<br/>(TTFT/E2E/Abstention)"]
    CLS -- "SEV1" --> RB["Deterministic Rollback<br/>prompt_v2.4 -> prompt_v2.3"]
    RB --> SAN["PII & Secret Sanitizer<br/>(sk-* / ghp_ / hf_ / PDPL)"]
    SAN --> REG["Golden Regression .jsonl<br/>(CI pytest Gate)"]
```

### 1. حساب مئينيات `p95` ومعدلات التقييم الإنتاجي

لنافذة تضم $N$ أثراً من آثار `OpenTelemetry GenAI`:

$$r_{\text{err}} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\bigl(\text{status}_i=\text{ERROR} \lor \text{http}_i \ge 500\bigr), \qquad r_{\text{cit-fail}} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\bigl(\neg\,\text{citation\_valid}_i\bigr)$$

$$r_{\text{abs}} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\bigl(\text{abstained}_i\bigr), \qquad r_{\text{sec}} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\bigl(\text{safety\_triggered}_i\bigr)$$

$$\text{TTFT}_{p95} = Q_{0.95}^{\text{linear}}\bigl(\{\text{ttft}_i\}_{i=1}^{N}\bigr), \qquad \text{E2E}_{p95} = Q_{0.95}^{\text{linear}}\bigl(\{\text{duration}_i\}_{i=1}^{N}\bigr)$$

### 2. قاعدة قرار التراجع الحتمي (`Rollback Trigger`)

يُفعّل التراجع التلقائي إلى `last_known_good` إذا وفقط إذا تحقق شرط تدهور حرج (`SEV1`) ناتج عن الإصدار الجديد:

$$\text{Rollback} = \Bigl(\bigl(r_{\text{err}} > 0.05\bigr) \lor \bigl(r_{\text{cit-fail}} > 0.10\bigr)\Bigr) \;\land\; \bigl(\theta_{\text{active}} \neq \theta_{\text{LKG}}\bigr)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تراجع صامت في الاستشهادات بعد تحديث الموجّه** | بقاء نسبة `HTTP 200` عند `100%` بينما يولّد النموذج أرقام مستندات مختلقة | تعديل صياغة `System Prompt` دون بوابة رصد لسمة `sdc.citation_valid` | ربط `CITATION_VERIFIER_SURGE` بتصنيف `SEV1` وإطلاق `Rollback` فوري إلى `last_known_good` |
| **2. قفزة امتناع مفاجئة (`Abstention Spike`)** | ارتفاع الإجابات الرافضة من `10%` إلى `45%` دون زيادة أخطاء `5xx` | خلل في فهرس المتجهات أو تشديد غير مقصود في فلاتر `ACL` أو عتبة الاسترجاع | تتبع `abstention_rate` كإشارة `SEV2` وفحص توزيع نتائج المسترجع فوراً |
| **3. تسريب أسرار `sk-proj-...` داخل ملفات التراجع** | نجاح اختبارات `pytest` بينما يحتوي ملف `golden.jsonl` على مفاتيح حقيقية | استخدام تعبير نمطي يلتقط `sk_` فقط ويهمل المفاتيح ذات الشرطات (`sk-proj-`، `sk-ant-`) | فرض `sanitize_trace_text()` واختبار عدم وجود تسريب (`contains_unsanitized_sensitive_data() == []`) قبل الكتابة |
| **4. تجاهل `TTFT` والاكتفاء بمتوسط `E2E`** | بطء ملحوظ في ظهور أول كلمة للمستخدمين مع بقاء متوسط الكمون مقبولاً | كسر `Prompt Caching` أو ارتفاع `reasoning_effort` في الإصدار التجريبي | قياس `TTFT p95` و`E2E p95` مستقليْن عبر `numpy.percentile(..., method="linear")` |
| **5. تكرار الحادث نفسه في الإصدار التالي** | عودة خلل الاستشهادات أو الحقن بعد أسبوعين من إصلاحه يدوياً | غياب مسار آلي لتحويل آثار الحادث إلى اختبارات دائمة في `CI` | تشغيل `export_sanitized_regression_cases()` وإلحاق الناتج بحزمة `pytest` الذهبية |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

```bash
# 1. تحليل النافذتين (السليمة والمتدهورة) وعرض قرار التراجع وحالات التراجع المنقّحة
PYTHONDONTWRITEBYTECODE=1 python3 examples/incident_monitor_and_runbook.py

# 2. تشغيل بوابة اختبارات إثبات البناء (11 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_incident_response_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **التقييم الإنتاجي وتصنيف الحوادث (25 دقيقة):** فهم مؤشرات الجودة اللحظية وقواعد التراجع الحتمي.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) وإصدار نطاقات `opentelemetry-sdk` حية.
3. **التنقيح وتصدير حالات التراجع (30 دقيقة):** التحقق من حجب مفاتيح `sk-proj-`/`sk-ant-`/`ghp_`/`hf_` وبيانات `PDPL` في `.jsonl`.
4. **بوابة إثبات البناء (35 دقيقة):** إكمال خلية `# TODO` و[`assignment.md`](assignment.md) واجتياز `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسة الاعتمادية والتقييم الإنتاجي
- [Google SRE Book — Managing Incidents](https://sre.google/sre-book/managing-incidents/) — الدليل القياسي لإدارة الحوادث الإنتاجية وتوزيع الأدوار والتخفيف السريع.
- [Google SRE Book — Postmortem Culture: Learning from Failure](https://sre.google/sre-book/postmortem-culture/) — منهجية التحليل بلا لوم وتحويل الحوادث إلى إجراءات وقائية دائمة.
- [OpenTelemetry — GenAI Metrics & Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/) — المواصفة القياسية لمؤشرات الكمون والرموز والأخطاء للنماذج اللغوية.
- [Evidently AI — LLM Evaluation Guide](https://www.evidentlyai.com/llm-guide/llm-evaluation) — دليل مفتوح لمراقبة جودة النماذج اللغوية ورصد الانحرافات الإنتاجية.
- [Langfuse — Open-Source LLM Observability & Tracing Docs](https://langfuse.com/docs) — توثيق مفتوح لتتبع الطلبات وربط الحوادث بمجموعات التقييم التراجعي.

### شروحات مرئية مختارة (YouTube)
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN)* — *أسباب هلوسة النماذج اللغوية وطرق رصدها والحد منها إنتاجياً.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *تشخيص حالات الإخفاق في الأنظمة الإنتاجية وبناء ضوابط التحقق.*

[المحطة السابقة: الحوكمة وتحسين التكلفة](../18-governance-and-cost-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-production-ai-service-monitoring/README.md)
