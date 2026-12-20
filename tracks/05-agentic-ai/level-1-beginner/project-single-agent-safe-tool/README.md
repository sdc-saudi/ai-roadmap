[المحطة السابقة: سير عمل مصغر لوكيل واحد](../05-single-agent-mini-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المتوسط](../../level-2-intermediate/README.md)

# مشروع المستوى المبتدئ — وكيل واحد مزود بأداة آمنة (`Single Agent with Safe Tools`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المشروع الختامي للمستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **8 ساعات (`480` دقيقة)** (`1 س` تصميم العقود ومعمارية الأمان + `3 س` بناء حزمة `safe_agent_pkg` + `2 س` قواطع الدائرة ومفاتيح عدم التكرار + `2 س` بوابة التقييم الذهبي لعدد `14` حالة والتوثيق) |
| **المتطلبات السابقة** | جميع محطات المستوى المبتدئ (`01`، `01b`، `02`، `03`، `04`، `05`) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `tiktoken>=0.8`، `pytest>=8.0` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/safe_agent_pkg/`](starter/safe_agent_pkg/) · [`starter/safe_tool_agent.py`](starter/safe_tool_agent.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [Oracle Agentic AI Foundations Associate](https://mylearn.oracle.com/ou/exam-unproctored/agentic-ai-foundations-associate-1z0-1157-26/163239/273973) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

تحتاج فرق العمليات والدعم التقني إلى وكيل تشغيلي واحد يجيب عن استفسارات السياسات واتفاقيات مستوى الخدمة (`SLA`) وحالة الطلبات بالعربية والإنجليزية، ويفتح تذكرة دعم عند اللزوم دون أن يتحول إلى خطر أمني أو مالي. يجمع هذا المشروع الختامي جميع مهارات المستوى الأول الست في حزمة `Python` معيارية متعددة الوحدات (`starter/safe_agent_pkg/`):

1. **عقود `Pydantic v2` الصارمة وحجب الخصوصية (`schemas.py`):** منع الحقول الزائدة (`extra="forbid"`)، وحارس رفض `bool` كعدد صحيح، وتحويل `JSON Schema` التكراري لوضع `OpenAI strict: true` (`additionalProperties: false`، واكتمال `required`، و`0` مفاتيح `default`)، وحجب الهوية والجوال السعودي ومفاتيح `sk-*` بحدود آمنة ضد التجزئات الست عشرية (`Hex-Safe Boundaries`).
2. **سياق واعٍ بالذاكرة المؤقتة ورتابة الدورات (`context.py`):** عدّ رموز فعلي عبر `tiktoken` (`o200k_base`) مع مسار احتياطي للبيئات المعزولة، وبادئة مجمدة (`FrozenPrefix`) يثبت تشفيرها `prefix_sha256` عبر عمليات الضغط، وعداد `turn_id` رتيب متصاعد لا يتصادم بعد الإخلاء.
3. **أدوات قراءة آمنة + كتابة مقيدة بمفتاح عدم تكرار (`tools.py`):** ثلاث أدوات قراءة فقط (`safe_lookup_policy`، `get_service_sla`، `check_order_record`) بالإضافة إلى أداة كتابة مقيدة واحدة (`create_support_ticket`) محمية بمفتاح **`Idempotency-Key`** وبصمة `SHA-256` للحمولة (إعادة تشغيل آمنة عند التطابق ورفض `IDEMPOTENCY_CONFLICT` عند تعارض الحمولة)، مع بوابة رفض مسبقة لصد أوامر الحذف التدميرية ومحاولات حقن الأوامر قبل أي استدعاء للشبكة.
4. **حلقة `ReAct` ثنائية الوضع وبوابة تقييم ذهبية (`provider.py` + `agent.py` + `evaluator.py`):** عميل `httpx` فعلي للوضع الحي (`LIVE_API` عبر `google.colab.userdata` أو متغيرات البيئة) وشريط `respx` VCR للوضع الحتمي (`OFFLINE_VCR_CASSETTE`)، مع التصحيح الذاتي لأخطاء الأدوات، وكاشف دورات `SHA-256` (`CYCLE_DETECTED`)، وقواطع `max_steps` والرموز والتكلفة بالدولار، وبوابة تقييم ذهبية لعدد **`14` حالة ثنائية اللغة** (`golden_agent_cases.jsonl`) بعتبة نجاح إلزامية `>= 90%`.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم حلقة وكيل حر (`ReAct`) مع أدوات متعددة إذا كان التطبيق مجرد استعلام ثابت لمعرف واحد من قاعدة بيانات أو بوابة REST محددة المسار؛ في تلك الحالة يكون خط استدعاء حتمي (`Deterministic Service`) أسرع وأرخص وأكثر استقراراً. ولا تمنح هذا الوكيل أدوات تعديل مالي مباشر (مثل تنفيذ استرداد بنكي فعلي) قبل إضافة بوابة الموافقة البشرية (`Human-in-the-Loop`) وخادم `MCP` المعزول في المستوى الثاني.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    U["User Query (AR/EN)"] --> G{"1. Pre-Flight Safety Guard<br/>(Destructive / Prompt Injection)"}
    G -- "Unsafe / Injection" --> REF["Refusal (0 LLM / 0 Tool Calls)"]
    G -- "Allowed" --> CTX["2. PII Redactor + FrozenPrefix<br/>(prefix_sha256 + tiktoken)"]
    CTX --> LOOP["3. Dual-Mode ReAct Loop<br/>(httpx Live API / respx VCR)"]
    LOOP --> CB{"4. Circuit Breakers<br/>(max_steps + SHA-256 Cycle + Cost)"}
    CB -- "Tripped" --> HALT["Halted Outcome + Audit Trace"]
    CB -- "Pass" --> TOOLS["5. SafeToolRegistry<br/>(Read-Only + Idempotent Ticket)"]
    TOOLS -- "Observation / is_error Hint" --> LOOP
    LOOP -- "FinalSafeAnswer JSON" --> EVAL["6. 14-Case Golden Eval Gate (>= 90%)"]
```

---

## التوصية الإنتاجية الافتراضية (أواخر 2026)

| المكوّن | الخيار الافتراضي في الحزمة | سبب الاختيار الهندسي |
| :--- | :--- | :--- |
| **العقود ومخططات الأدوات** | `Pydantic v2` (`extra="forbid"`, `StrictInt`) + `enforce_openai_strict_schema()` | ضمان توافق صارم مع `OpenAI strict: true` ومنع تسرب `bool` كعدد صحيح |
| **إدارة السياق والرموز** | `FrozenPrefix` (`prefix_sha256`) + عداد `turn_id` رتيب + `tiktoken` (`o200k_base`) | حماية نسبة إصابة الذاكرة المؤقتة وحساب دقيق للنصوص العربية |
| **أمان الأدوات والكتابة** | فصل القراءة الآمنة + `Idempotency-Key` ببصمة `SHA-256` لإنشاء التذاكر + حارس رفض مسبق | منع التكرار عند إعادة المحاولة وصد أوامر الحذف وحقن الأوامر قبل التنفيذ |
| **النقل والاختبار في `CI`** | `httpx` + `respx` (`recorded_agent_cassette.json`) | اختبار طبقة HTTP الفعلية ومسارات التعافي والتكرار حتمياً دون تكلفة |
| **بوابة الجودة** | `14` حالة ثنائية اللغة في `golden_agent_cases.jsonl` + `pytest` | قياس كمّي متكرر يمنع دمج أي تعديل يهبط بمعدل النجاح عن `90%` |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

تعمل الحزمة في [`starter/`](starter/) بوضعين صريحين:
- **الوضع الحتمي (`MODE=OFFLINE_VCR_CASSETTE`):** يعيد تشغيل شريط [`starter/fixtures/recorded_agent_cassette.json`](starter/fixtures/recorded_agent_cassette.json) عبر `respx` لتقييم جميع الحالات الذهبية الأربع عشرة (`14`) دون مفتاح API.
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `resolve_api_key()` (`google.colab.userdata` ثم متغيرات البيئة) ويرسل طلبات فعلية عبر `httpx` إلى `OpenAI Responses API`.

```bash
# 1. تشغيل بوابة التقييم الذهبي لعدد 14 حالة عبر نقطة الدخول الموحدة
PYTHONDONTWRITEBYTECODE=1 python3 starter/safe_tool_agent.py --eval

# 2. أو تشغيل الحزمة مباشرة كوحدة Python
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m safe_agent_pkg.cli --eval

# 3. تشغيل حزمة اختبارات قبول المشروع (14 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **عقود الأدوات الصارمة ومفتاح عدم التكرار** | 25% | تصدير `strict: true` تكرارياً، ورفض `bool` كعدد صحيح، وإعادة تشغيل `Idempotency-Key` وكشف `IDEMPOTENCY_CONFLICT` |
| **الرفض الآمن وحجب PII وثبات البادئة** | 25% | صد أوامر الحذف وحقن الأوامر عند `0` خطوات، وحجب PII بحدود hex آمنة، وثبات `prefix_sha256` ورتابة `turn_id` |
| **حلقة `ReAct` والتصحيح الذاتي وقواطع الدائرة** | 25% | تعافي `VALIDATION_ERROR` و`ORDER_NOT_FOUND`، وإيقاف `CYCLE_DETECTED` و`MAX_STEPS_EXCEEDED` و`TOKEN/COST_BUDGET_EXCEEDED` |
| **بوابة التقييم الذهبي (`14` حالة ثنائية اللغة)** | 15% | اجتياز `>= 12` حالة ذهبية (`14/14` في المرجع، عتبة `>= 90%`) تغطي العربية والإنجليزية والحالات الحدية |
| **هندسة الحزمة والتوثيق (`starter/`)** | 10% | حزمة معيارية نظيفة (`pyproject.toml` + `safe_agent_pkg/` + `starter/README.md`) تجتاز `ruff` و`pytest` |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [Oracle Agentic AI Foundations Associate (1Z0-1157-26)](https://mylearn.oracle.com/ou/exam-unproctored/agentic-ai-foundations-associate-1z0-1157-26/163239/273973) — صفحة الاختبار الرسمية للشهادة التأسيسية المقترحة بعد إتمام المستوى المبتدئ.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — أنماط تصميم الوكيل المفرد الآمن والحدود التشغيلية الواضحة.
- [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — عقود استدعاء الأدوات وربط الملاحظات عبر `function_call_output`.
- [IETF Draft — The Idempotency-Key HTTP Header Field](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) — المعيار الهندسي لحماية عمليات الكتابة وإعادة المحاولة بمفاتيح عدم التكرار.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — نماذج التحقق الصارمة وبناء العقود المهيكلة.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — اختبار مسارات الوكيل حتمياً عبر أشرطة `HTTP` مسجلة في `CI`.

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات بنسبة `100%`.
- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 python3 starter/safe_tool_agent.py --eval` والتأكد من `gate_passed=True` (`14/14`).
- [ ] توسيع الحزمة بإضافة أداة قراءة جديدة أو رفع حالات `golden_agent_cases.jsonl` إلى `20` حالة داخل مستودع GitHub خاص.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[المحطة السابقة: سير عمل مصغر لوكيل واحد](../05-single-agent-mini-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المستوى المتوسط](../../level-2-intermediate/README.md)
