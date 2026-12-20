[المحطة السابقة: ميزانيات التكلفة وزمن الاستجابة](../15-cost-and-latency-budgets/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المحترف](../../level-4-professional/README.md)

# مشروع المستوى المتقدم — سير عمل متعدد الوكلاء مع تتبع واختبارات (`Multi-Agent Workflow with Tracing and Tests`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المشروع الختامي للمستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **14 ساعة (`840` دقيقة)** (`2.5 س` تصميم رسم `LangGraph` المنسّق والعمال والمقيّم والمحسّن + `2.5 س` بناء مخزن `SQLite WAL` والإيجار ورموز التسوير وصندوق الإرسال المعاملاتي + `2.5 س` تتبع `OpenTelemetry` القياسي ومحلل المسار الحرج وحجب البيانات الحساسة + `2.5 س` تتبع التلوث التلقائي وعزل `Dual-LLM` ضد الحقن و`SSRF` + `2 س` حاكم `tiktoken` للميزانية والكمون + `2 س` بوابة التقييم الذهبي و`16` اختبار قبول) |
| **المتطلبات السابقة** | جميع محطات المستوى المتقدم (`11`، `12`، `13`، `14`، `14b`، `15`) |
| **الحزم الفعلية** | `langgraph>=0.3`، `opentelemetry-sdk>=1.25`، `pydantic>=2.9`، `tiktoken>=0.7`، `httpx>=0.27`، `respx>=0.21`، `numpy>=1.26`، `sqlite3` القياسية، `pytest>=8.0` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/multi_agent_pkg/`](starter/multi_agent_pkg/) · [`starter/multi_agent_system.py`](starter/multi_agent_system.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [GitHub Agentic AI Developer (GH-600)](https://learn.microsoft.com/en-us/credentials/certifications/agentic-ai-developer/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

عند وقوع حادث إنتاجي عالي الخطورة (مثل تشبع مجمع اتصالات `Redis` أو انتهاء شهادة `TLS` أو سيل رسائل `Webhook` مشبوهة تحتوي على محاولات حقن أوامر غير مباشر)، يحتاج فريق الموثوقية إلى نظام متعدد الوكلاء قادر على التحقيق المتوازي وصياغة التقرير ومراجعته ونشر الإشعار، **دون أن ينهار عند تعطل العملية منتصف التشغيل، ودون تكرار الإشعار الخارجي، ودون تسريب أسرار أو بيانات شخصية في سجلات التتبع، ودون انفلات الفاتورة أو الكمون**.

يجمع هذا المشروع الختامي كافة مهارات المستوى المتقدم الست داخل حزمة `Python` معيارية إنتاجية ([`starter/multi_agent_pkg/`](starter/multi_agent_pkg/)) خالية تماماً من المحاكيات النصية والرايات الوهمية:

1. **تنسيق `LangGraph` بنمط المنسّق والعمال والمقيّم والمحسّن (`graph.py` + `schemas.py`):** رسم `StateGraph` حقيقي يوزع التحقيق بين `log_researcher` و`quarantined_security_reader`، ثم ينتقل إلى `report_writer` وحلقة مراجعة مقيدة `evaluator_optimizer` عبر عميل `httpx` ثنائي الوضع (اتصال حي بواجهة OpenAI Responses API عبر `resolve_api_key` وأسرار Colab أو شريط `respx` VCR في [`starter/fixtures/recorded_multi_agent_cassette.json`](starter/fixtures/recorded_multi_agent_cassette.json)) مع مخططات `OpenAI strict: true` التكرارية (`additionalProperties: false`، اكتمال `required`، و`0` مفاتيح `default`).
2. **التعافي المتين فوق `SQLite WAL` وصندوق الإرسال المعاملاتي (`storage.py`):** نقاط حفظ ملفية في وضع `PRAGMA journal_mode=WAL` محمية بإيجار زمني ورموز تسوير رتيبة (`Fencing Tokens`) بساعة قابلة للحقن لرفض العمال المتأخرين (`STALE_FENCE_TOKEN`)، مع التزام ذري واحد يجمع حفظ التقرير النهائي وإدراج حدث الإشعار في جدول `transactional_outbox` لضمان `dispatch_count == 1` عبر الانهيار وإعادة التشغيل.
3. **التتبع القياسي عبر `OpenTelemetry` ومحلل المسار الحرج (`telemetry.py`):** `TracerProvider` حقيقي يصدر نطاقات أب-ابن بوسوم `gen_ai.*` ومعرّفات `32-hex trace_id` و`16-hex span_id`، وحساب زمن المسار الحرج الفعلي عبر تداخل الفروع المتوازية (`critical_path_ms < naive_sum_ms`)، ومعالج حجب مسبق `PIIRedactingSpanProcessor` بحدود hex آمنة يحجب مفاتيح `sk-proj-`/`sk-ant-`/`ghp_`/`hf_` والهوية والجوال والآيبان والبريد دون إتلاف `trace_id` أو `SHA-256`.
4. **الأمن متعدد الطبقات وحاكم الميزانية والكمون (`security.py` + `budgets.py` + `evaluator.py`):** تتبع تلوث تلقائي (`TaintedValue` و`tainted_format` و`declassify_with_policy`)، وقارئ معزول بلا أي أدوات (`"tools": []`) وفواصل `Spotlighting` عشوائية أمام موزّع صلاحيات يصد التلوث و`SSRF` وتسرب الأسرار، مقترناً بحاكم `tiktoken` (`o200k_base`) لرموز التخزين المؤقت والاستدلال والتخفيض الناعم (`frontier/high -> fast/low`) وقاطع الدائرة الصلب وبوابة تقييم ذهبي لعدد `6` حالات ثنائية اللغة ([`starter/fixtures/golden_multi_agent_eval.jsonl`](starter/fixtures/golden_multi_agent_eval.jsonl)).

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ نظام وكلاء متعددين فوق `LangGraph` مع مخزن `SQLite WAL` وصندوق إرسال معاملاتي ومراجعة تكرارية لمهمة استعلامية قصيرة أحادية الخطوة لا تملك آثاراً جانبية ولا تتعرض لمستندات خارجية غير موثوقة؛ في تلك الحالة يكفي استدعاء منظم واحد (`Structured Outputs`) مع تتبع بسيط. يصبح هذا التصميم ضرورياً فور اجتماع التحقيق المتوازي وطول زمن التشغيل والبيانات الخارجية غير الموثوقة والإشعارات ذات الأثر الجانبي.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    REQ["Incident Task + Untrusted Note"] --> ORCH["1. LangGraph Orchestrator<br/>(SQLite WAL Lease + Fence)"]
    ORCH --> W1["2a. Log Researcher<br/>(Parallel OTel Span)"]
    ORCH --> W2["2b. Quarantined Security Reader<br/>(Spotlighting · tools=[] · Tainted)"]
    W1 & W2 --> WRI["3. Report Writer<br/>(tiktoken Budget Governor)"]
    WRI --> EVAL{"4. Evaluator-Optimizer<br/>Approved or Max Revisions?"}
    EVAL -- "Revise" --> WRI
    EVAL -- "Approved" --> OUT["5. Privileged Dispatcher +<br/>SQLite Transactional Outbox"]
    OUT --> DONE["dispatch_count == 1 +<br/>Redacted OTel Trace + Critical Path"]
```

---

## التوصية الإنتاجية الافتراضية (أواخر 2026) ومعادلات الموثوقية

| الطبقة الهندسية | التوصية الافتراضية في المشروع | لماذا هي الخيار الأفضل إنتاجياً؟ |
| :--- | :--- | :--- |
| **تنسيق الوكلاء المتعددين** | `LangGraph StateGraph` بنمط **المنسّق والعمال + المقيّم والمحسّن** ومخططات `strict: true` | تحكّم حتمي بالانتقالات وحدود المراجعة مع توازي حقيقي للعمال وقابلية اختبار عبر `respx` |
| **التعافي والآثار الجانبية** | `SQLite WAL` + إيجار برمز تسوير رتيب (`Fencing Token`) + `Transactional Outbox` | يمنع الكتابة المتضاربة من العمال المتأخرين ويضمن تسليم الإشعار مرة واحدة (`dispatch_count == 1`) |
| **المراقبة والخصوصية** | `opentelemetry-sdk` القياسي (`gen_ai.*`) + `PIIRedactingSpanProcessor` بحدود hex آمنة | تتبع شجري بلا نطاقات يتيمة مع قياس المسار الحرج الحقيقي ومنع تسرب الأسرار والبيانات الشخصية |
| **الأمن وضبط الميزانية** | عزل `Dual-LLM` (`tools=[]`) + تتبع تلوث تلقائي + حاكم `tiktoken` (`frontier/high -> fast/low`) | يصد الحقن غير المباشر و`SSRF` حتمياً ويمنع تضخم فواتير رموز الاستدلال والكمون |

### المعادلات الرياضية الحاكمة للنظام

1. **زمن المسار الحرج للتوازي مقابل الجمع الساذج (`Critical Path vs Naive Sum`):**
   عندما يعمل $m$ عاملين متوازيين على فترتين متداخلتين $[s_1, e_1]$ و$[s_2, e_2]$، فإن مساهمتهما الحقيقية في زمن التنفيذ هي قياس اتحاد الفترات وليس مجموعها:

$$L_{\text{critical}} = \mu\!\left(\bigcup_{i=1}^{n} [s_i, e_i]\right) \;<\; \sum_{i=1}^{n} (e_i - s_i) = L_{\text{naive}}$$

2. **اتساق بوابة التقييم الذهبي ($\text{pass}^k$) وذيل الكمون ($P_{95}$):**
   لضمان استقرار النظام عبر التشغيلات المتكررة في التكامل المستمر (`CI`)، تُقاس موثوقية اجتياز ثلاث جولات متتالية إلى جانب شريحة $P_{95}$ لزمن المسار الحرج:

$$\text{pass}^3 = \hat{p}^3, \qquad \text{GatePass} \iff \bigl(\text{pass\_rate} = 1.0\bigr) \;\land\; \bigl(\text{OrphanSpans} = 0\bigr) \;\land\; \bigl(\text{PIILeaks} = 0\bigr)$$

---

## أعطال الإنتاج الشائعة التي تعالجها الحزمة

| العطل الإنتاجي | كيف تكتشفه الحزمة وتمنعه؟ |
| :--- | :--- |
| **1. انهيار العامل منتصف التشغيل وتكرار إرسال الإشعار** | يحفظ `DurableWorkflowStore` نقاط الحفظ في `SQLite WAL` ويلتزم بجدول `transactional_outbox` في معاملة واحدة، فيتجاوز الاستئناف الخطوات المكتملة مع بقاء `dispatch_count == 1` |
| **2. عامل قديم (`Zombie Worker`) يكتب فوق حالة عامل جديد** | يتحقق `_assert_fence_valid()` داخل `BEGIN IMMEDIATE` من تطابق `fence_token` وانتهاء المهلة عبر الساعة الرتيبة ويرفع `StaleFenceError` |
| **3. حقن أوامر خبيث داخل مذكرة مورد خارجية** | يعزل `worker.quarantined_security_reader` المذكرة بفاصل `Spotlighting` عشوائي ويرسل `"tools": []`، ويحجب `PrivilegedActionDispatcher` أي مستلم أو رابط ملوث برمز `CONTROL_PARAM_TAINTED` |
| **4. تسرب مفاتيح `sk-proj-*` أو هوية وطنية داخل تتبع `OTel`** | ينقّح `PIIRedactingSpanProcessor` كل صفات النطاقات قبل التصدير بحدود hex آمنة تحفظ سلامة `32-hex trace_id` و`64-hex SHA-256` |
| **5. تضخم التكلفة أو خرق SLA في حلقة المراجعة** | يطبّق `CapstoneBudgetGovernor` التخفيض الناعم (`frontier/high -> fast/low`) وقواطع الدائرة الصلبة (`HARD_COST_CAP_EXCEEDED` و`LATENCY_SLA_EXCEEDED`) قبل الخطوة المكلفة |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

```bash
# 1. تشغيل العرض المتكامل فوق LangGraph وSQLite WAL وOpenTelemetry (شريط respx VCR)
PYTHONDONTWRITEBYTECODE=1 python3 starter/multi_agent_system.py --offline

# 2. تشغيل بوابة التقييم الذهبي لعدد 6 حالات ثنائية اللغة
PYTHONDONTWRITEBYTECODE=1 python3 starter/multi_agent_system.py --eval

# 3. تشغيل حزمة اختبارات القبول الكاملة (16 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **تنسيق `LangGraph` وعقود `OpenAI strict: true`** | 25% | إتمام المنسّق والعمال وحلقة المقيّم والمحسّن بالعربية والإنجليزية مع `strict: true` و`0` مفاتيح `default` |
| **متانة `SQLite WAL` والتسوير وصندوق الإرسال المعاملاتي** | 25% | استئناف موثوق بعد `SimulatedCrashError` مع `dispatch_count == 1` ورفض `STALE_FENCE_TOKEN` |
| **تتبع `OpenTelemetry` والمسار الحرج وحجب البيانات الحساسة** | 25% | `0` نطاقات يتيمة، تحقق `critical_path_ms < naive_sum_ms`، وحجب الأسرار والهوية والجوال مع سلامة `SHA-256` |
| **الأمن التلقائي للتلوث وحاكم الميزانية وبوابة التقييم الذهبي** | 25% | صد الحقن و`SSRF` (`tools == []`)، التخفيض الناعم وقواطع الدائرة، واجتياز `6/6` (`pass^3 = 1.0`) في التقييم الذهبي |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [GitHub Agentic AI Developer (GH-600)](https://learn.microsoft.com/en-us/credentials/certifications/agentic-ai-developer/) — صفحة الشهادة الرسمية المقترحة بعد إتمام المستوى المتقدم في بناء وحوكمة الأنظمة الوكيلة.
- [LangGraph — Workflows and Multi-Agent Patterns](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — توثيق أنماط المنسّق والعمال والمقيّم والمحسّن في `LangGraph`.
- [OpenTelemetry — Traces Concept](https://opentelemetry.io/docs/concepts/signals/traces/) — المعيار المفتوح للتتبع الشجري ومعرّفات النطاقات.
- [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) — حقول التتبع القياسية لعمليات النماذج والوكلاء.
- [SQLite — Write-Ahead Logging (WAL)](https://www.sqlite.org/wal.html) — آلية المتانة والقراءة المتزامنة في `SQLite WAL`.
- [CaMeL — Defeating Prompt Injections by Design (arXiv:2503.18813)](https://arxiv.org/abs/2503.18813) — الورقة المرجعية لفصل الصلاحيات وتتبع التلوث ضد حقن الأوامر.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — تشغيل أشرطة `HTTP` حتمياً لاختبارات التكامل المستمر (`CI`).

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات (`16/16`) بنسبة `100%`.
- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 python3 starter/multi_agent_system.py --eval` والتأكد من `gate_passed=true` (`6/6` و`pass_pow_3=1.0`).
- [ ] توسيع الحزمة بعامل متخصص ثالث داخل مستودع GitHub خاص مع اختبار تعافٍ وميزانية مخصص.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

[المحطة السابقة: ميزانيات التكلفة وزمن الاستجابة](../15-cost-and-latency-budgets/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المستوى المحترف](../../level-4-professional/README.md)
