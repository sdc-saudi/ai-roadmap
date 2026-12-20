# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أنظمة الذكاء الاصطناعي ودورة حياتها

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء خط دورة حياة متكامل (`InputGuard -> PromptSpec -> LLMAdapter -> TicketClassification -> TelemetryRecord -> GoldenCheckResult`) يعمل عبر `httpx` و`respx` ويجتاز جميع اختبارات `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء المعايير التالية آلياً في [`tests/test_lifecycle_checkpoint.py`](tests/test_lifecycle_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صرامة عقود `Pydantic v2`** | `100% strict` | رفض أي حقل دخيل عبر `ConfigDict(extra="forbid")` في `SystemRequest` و`TicketClassification` والتحقق من وجود `{ticket_text}` في `PromptSpec` |
| **تتبع إصدارات الأوامر** | `sha256` حتمي | تطابق بصمة `sha256` لنفس الموجه وتغيّرها فور تعديل النص أو رقم الإصدار |
| **حراسة المدخلات والأسرار** | `0` أسرار مسرّبة | رفض المدخلات الفارغة والمتجاوزة للطول، وتنقيح `sk-...` و`Bearer ...` والأرقام الحساسة قبل بناء حمولة `HTTP` الصادرة |
| **ثنائية المزوّدين (`httpx` + `respx`)** | `OpenAI` + `Anthropic` | إرسال طلبات `HTTP` فعلية إلى `/v1/responses` و`/v1/messages` بالترويسات الرسمية والتبديل بينهما دون تعديل سطر واحد في `AISystemLifecyclePipeline` |
| **رصد الأعطال والتكلفة** | دقة `1e-8 USD` | حساب التكلفة بدقة من `usage` وتسجيل حالات `validation_error` و`provider_error` و`guard_rejected` داخل `telemetry_log` |
| **بوابة الاختبار الذهبي** | `v1 < 1.0` و`v2 == 1.0` | فشل `PROMPT_V1` (`50%`) في تصعيد حوادث الانقطاع ونجاح `PROMPT_V2` (`100%`) عبر كلا المزوّدين |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص ثنائية النقل وحراسة الأسرار (10 دقائق)
افحص [`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) وشريط التسجيل [`examples/fixtures/recorded_provider_cassette.json`](examples/fixtures/recorded_provider_cassette.json)، وتأكد من الآتي:
1. كيف يفصل `OpenAIResponsesAdapter` (`instructions` + `input` + `Authorization: Bearer ...`) عن `AnthropicMessagesAdapter` (`system` + `messages` + `x-api-key` + `anthropic-version`) مع إرجاع نفس الكائن `NormalizedLLMResponse`.
2. كيف يمنع `InputGuard.check_and_sanitize()` وصول أي سر خام إلى سلك الشبكة (`wire_payload`) قبل استدعاء `http.post(...)`.

### المهمة 2 — تشخيص أعطال العقد والشبكة وبوابة `v1` مقابل `v2` (10 دقائق)
تحقق عبر الاختبارات من مسارات الكسر الثلاثة المسجلة في الكاسيت:
1. مدخل `trigger_invalid_schema` يرفع `OutputContractError` ويسجل `status="validation_error"` في `telemetry_log`.
2. مدخل `trigger_upstream_503` يرفع `ProviderTransportError` ويسجل `status="provider_error"` مع تكلفة `0.0`.
3. مقارنة `run_golden_check()` بين `PROMPT_V1` (`2/4`) و`PROMPT_V2` (`4/4`) وارتباط النتيجة ببصمة `prompt_sha256`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة التحدي `# TODO` في **القسم الرابع** (`build_prompt_v3_audit()`):
1. أنشئ مواصفة موجه جديدة `PromptSpec` بإصدار `prompt_version="v3"` تتضمن قاعدة واضحة لتصنيف شكاوى الفوترة (`billing`).
2. تحقق من أن بصمة `v3.sha256` تختلف عن `PROMPT_V2.sha256`.
3. شغّل `InputGuard` على تذكرة عربية تحتوي مفتاح API مسرّباً وتأكد من إرجاع `secrets_redacted >= 1` وغياب المفتاح من النص المنقّح.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/ai_lifecycle_simulator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_lifecycle_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `02`

- [ ] تشغيل [`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) والتحقق من ظهور شعار `MODE=OFFLINE_VCR_CASSETTE` ونتائج المقارنة بين `v1` و`v2`.
- [ ] اجتياز جميع اختبارات [`tests/test_lifecycle_checkpoint.py`](tests/test_lifecycle_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من عدم تسرب أي سر إلى حمولة الطلب.
- [ ] استيعاب متى يكون الحل البرمجي الحتمي أفضل من إدخال نموذج لغوي في المسار.

[العودة إلى صفحة المحطة](README.md)
