[المحطة السابقة: تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء](../04-ai-ux-and-error-handling/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المتوسط](../../level-2-intermediate/README.md)

# مشروع المستوى المبتدئ — مساعد تذاكر ذكي بمخرجات مهيكلة (`Structured AI Support Assistant`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المشروع الختامي للمستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **8 ساعات (`480` دقيقة)** (`1 س` تصميم العقود والمعمارية + `3 س` بناء الحزمة والوحدات + `2 س` المتانة وحالات الحافة + `2 س` التقييم الذهبي `15` حالة والتوثيق) |
| **المتطلبات السابقة** | جميع محطات المستوى المبتدئ (`01`، `02`، `03`، `03b`، `04`) |
| **الحزم الفعلية** | `pydantic>=2.9`، `tiktoken>=0.8`، `httpx>=0.27`، `tenacity>=9.0`، `respx>=0.21`، `pytest` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/assistant_pkg/`](starter/assistant_pkg/) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [AWS Certified AI Practitioner (AIF-C01)](https://aws.amazon.com/certification/certified-ai-practitioner/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

تستقبل فرق الدعم التقني والعمليات يومياً مئات التذاكر غير المهيكلة بالعربية والإنجليزية ولغة مختلطة (مثل: `"نواجه خطأ ERR_429 على /v1/responses"` أو `"خصم مكرر بقيمة 1890 ريالاً عبر مدى"`). تحويل هذه الرسائل إلى سجلات قابلة للتوجيه الآلي دون فقدان الموثوقية يتطلب توحيد كل مهارات المستوى الأول في حزمة `Python` حقيقية متعددة الوحدات:

1. **إدارة ميزانية الرموز وحماية الأسرار (`tokenizer.py`):** استخدام `tiktoken` (`o200k_base`) لقياس استهلاك النصوص العربية والإنجليزية بدقة قبل الإرسال، ورفض المدخلات المتجاوزة لحد السياق، وحجب مفاتيح `sk-*` وأرقام البطاقات تلقائياً.
2. **عقود `Pydantic v2` الصارمة ومعالجة الرفض (`schemas.py`):** منع الحقول الإضافية (`extra="forbid"`)، وفرض القيود المتقاطعة عبر `@model_validator` (إلزام تحديد `escalation_team` للتذاكر العاجلة `urgent`، ومنع تصنيف التذاكر الأمنية كأولوية منخفضة)، وتصدير `JSON Schema` صارم (`additionalProperties: false`) مع معالجة رفض النموذج (`type="refusal"`) بوضوح.
3. **المتانة وإصلاح الأخطاء المحدود (`providers.py` + `resilience.py`):** استدعاء `OpenAI Responses API` عبر `httpx` مع `tenacity` (`wait_exponential_jitter`) على `429/503` فقط دون إعادة محاولة `400/401`، وقاطع دائرة (`CircuitBreaker`) يحوّل للنموذج الاحتياطي عند تكرار الانقطاع، ومحاولة إصلاح واحدة (`1-Shot Repair`) عند فشل التحقق من المخطط.
4. **بوابة التقييم الذهبي الآلية (`pipeline.py` + `golden_cases.jsonl`):** اختبار الحزمة على **`15` حالة ذهبية ثنائية اللغة** (بما فيها حالتا حقن أوامر تتطلبان الرفض الصريح) ومنع اعتماد أي إصدار تهبط نسبة نجاحه عن العتبة المحددة (`>= 90%`).

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم نموذجاً لغوياً كبيراً لتصنيف حقول ذات قواعد قطعية بسيطة يمكن حسمها مباشرة من بيانات منظمة (مثل رمز خطأ `HTTP` قادم من نظام المراقبة نفسه أو رقم فاتورة مختار من قائمة منسدلة). استثمر النماذج اللغوية فقط في النصوص الحرة الغامضة متعددة اللغات، مع إبقاء طبقة `Pydantic` وبوابة التقييم الذهبي حاجزاً إلزامياً قبل أي إجراء تشغيلي.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    IN["Raw AR/EN Ticket"] --> SAN["1. Sanitizer & Secret Redactor"]
    SAN --> TOK["2. tiktoken Budget Guard (o200k_base)"]
    TOK --> BLD["3. Delimited Prompt + Strict JSON Schema"]
    BLD --> CB{"4. Circuit Breaker + Tenacity Retry"}
    CB -- "Primary OK" --> LLM["OpenAI Responses API / respx VCR"]
    CB -- "OPEN / 503 Outage" --> FB["Fallback Model (gpt-4.1-nano)"]
    LLM --> VAL{"5. Pydantic v2 / Refusal Check"}
    FB --> VAL
    VAL -- "Schema Violation (1st)" --> REP["Bounded 1-Shot Repair"]
    REP --> VAL
    VAL -- "Refusal" --> REF["Typed RefusalOutcome"]
    VAL -- "Valid" --> OUT["AssistantResult + Telemetry + 15-Case Eval Gate"]
```

---

## التوصية الإنتاجية الافتراضية (أواخر 2026)

| المكوّن | الخيار الافتراضي في الحزمة | سبب الاختيار الهندسي |
| :--- | :--- | :--- |
| **العقود والتحقق** | `Pydantic v2` (`extra="forbid"`, `@model_validator`) | فصل قواعد العمل الحتمية عن سلوك النموذج الاحتمالي |
| **عدّ الرموز** | `tiktoken` (`o200k_base`) | حساب دقيق لتضخم الرموز العربية قبل الفوترة واقتطاع السياق |
| **النقل والاختبار** | `httpx` + `respx` (`RecordedVCRRouter`) | اختبار طبقة `HTTP` الفعلية ورؤوس المصادقة دون اتصال شبكي أو تكلفة في `CI` |
| **المتانة** | `tenacity` (`wait_exponential_jitter`) + `CircuitBreaker` | حماية البوابة من عواصف `429` وانقطاعات `503` مع فشل فوري لأخطاء `400/401` |
| **بوابة الجودة** | `15` حالة `.jsonl` + `pytest` | قياس كمّي متكرر لدقة التصنيف والأولوية واللغة والرفض الأمني في كل تعديل |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

تعمل الحزمة في [`starter/`](starter/) بنمطين صريحين:
- **الوضع الحتمي (`OFFLINE_VCR_CASSETTE`):** يعيد تشغيل شريط استجابات `HTTP` المسجل في [`starter/fixtures/recorded_cassette.json`](starter/fixtures/recorded_cassette.json) عبر `respx` لاختبار الخط كاملاً وجميع الحالات الذهبية الخمس عشرة (`15`) دون مفتاح API.
- **الوضع الحي (`LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `google.colab.userdata` أو متغيرات البيئة ويرسل طلباً فعلياً عبر `httpx` إلى `OpenAI Responses API` بمخطط `Structured Outputs` صارم.

```bash
# 1. تشغيل بوابة التقييم الذهبي لعدد 15 حالة ثنائية اللغة
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m assistant_pkg.cli --eval

# 2. تشغيل حزمة اختبارات قبول المشروع (10 اختبارات إلزامية)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **صحة العقود المهيكلة والإصلاح والرفض** | 30% | رفض الحقول الزائدة (`extra="forbid"`)، إلزام `escalation_team` للعاجل، نجاح الإصلاح من محاولة واحدة، ومعالجة `type="refusal"` |
| **حراسة ميزانية الرموز وحماية الأسرار** | 20% | عدّ فعلي عبر `tiktoken`، رفض التذاكر المتجاوزة للحد، وحجب مفاتيح `sk-*` قبل وصولها للمزوّد |
| **المتانة وإعادة المحاولة وقاطع الدائرة** | 20% | تعافي `429` عبر `tenacity`، صفر إعادة محاولة لأخطاء `400/401`، ودورة `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` مع التحويل للاحتياطي |
| **بوابة التقييم الذهبي (`15` حالة ثنائية اللغة)** | 20% | تحقيق `pass_rate >= 0.90` (`15/15` في المرجع) ورفض التراجع تلقائياً عند انخفاض الجودة |
| **هندسة الحزمة والتوثيق (`starter/`)** | 10% | وجود `starter/pyproject.toml`، و`starter/README.md`، وحزمة معيارية نظيفة تجتاز `ruff` و`pytest` |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — فرض مخطط `JSON Schema` صارم ومعالجة حالات الرفض.
- [Pydantic v2 — Validators & Models](https://docs.pydantic.dev/latest/concepts/validators/) — بناء التحقق المتقاطع بين الحقول (`@model_validator`).
- [OpenAI tiktoken — Fast BPE Tokenizer](https://github.com/openai/tiktoken) — عدّ الرموز الفعلي للنصوص العربية والإنجليزية.
- [Tenacity — Retrying with Exponential Backoff & Jitter](https://tenacity.readthedocs.io/en/latest/) — سياسات إعادة المحاولة الآمنة في الإنتاج.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — اختبار استدعاءات `httpx` حتمياً عبر أشرطة `HTTP` مسجلة في `CI`.

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات بنسبة `100%`.
- [ ] تشغيل بوابة التقييم الذهبي لعدد `15` حالة والتأكد من `gate_passed=True`.
- [ ] توثيق التعديلات الشخصية (إضافة فئة جديدة أو توسيع حالات `.jsonl` إلى `25` حالة) داخل مستودع GitHub خاص.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[المحطة السابقة: تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء](../04-ai-ux-and-error-handling/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المستوى المتوسط](../../level-2-intermediate/README.md)
