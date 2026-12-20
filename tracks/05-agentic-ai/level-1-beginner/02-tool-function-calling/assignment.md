# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | استدعاء الأدوات والدوال

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء سجل أدوات صارم عبر `Pydantic v2` مع حارس رفض `bool` كعدد صحيح، وتصدير المخططات لصيغتي `OpenAI strict: true` و`Anthropic tool_use`، وإثبات الاستدعاء المتوازي والتصحيح الذاتي عبر شريط `respx` VCR.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_tool_calling_checkpoint.py`](tests/test_tool_calling_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حارس `bool` كعدد صحيح** | `100% blocked` | رفض تمرير `True` أو `False` إلى `downtime_minutes` أو `window_days` مع رسالة `VALIDATION_ERROR` صريحة |
| **تصدير `OpenAI strict: true`** | `recursive valid` | فرض `additionalProperties: false`، واكتمال `required`، و`0` مفاتيح `default`، وتجريد `$ref` في الجذر وفي `$defs` |
| **تصدير `Anthropic tool_use`** | `3 / 3 tools` | احتواء كل أداة على `name` و`description` و`input_schema` مع `additionalProperties: false` |
| **الاستدعاء المتوازي في دورة واحدة** | `3 parallel calls` | تنفيذ `lookup_service_owner` و`check_service_slo` و`calculate_sla_credit` معاً مع حفظ `call_id` |
| **التصحيح الذاتي بالأخطاء المهيكلة** | `2 recovery flows` | تعافي النموذج في الدورة الثانية بعد `VALIDATION_ERROR` و`SERVICE_NOT_FOUND` و`UNKNOWN_TOOL` عبر `hint` |
| **زمن التشغيل دون اتصال** | `< 3s` | اجتياز جميع اختبارات `pytest` حتمياً عبر شريط VCR دون اتصال شبكي أو مفتاح حي |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص التحويل التكراري وتصدير المزوّدين (10 دقائق)
افحص [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) وتحقق من النقاط التالية:
1. لماذا يُعدّ `StrictInt` مرفقاً بحارس `isinstance(value, bool)` ضرورياً لحماية `downtime_minutes`؟
2. كيف تعالج دالة `enforce_openai_strict_schema()` الحقل المتداخل الاختياري `context: OutageContext | None` داخل `$defs` و`anyOf` دون إبقاء مفاتيح `default` أو مفاتيح مرافقة لعقدة `$ref`؟
3. كيف يختلف تنسيق `to_openai_function_call_output()` عن `to_anthropic_tool_result()` مع الحفاظ على الحمولة المهيكلة نفسها؟

### المهمة 2 — تتبع الاستدعاء المتوازي والتصحيح الذاتي عبر شريط VCR (10 دقائق)
راجع السيناريوهات الثلاثة في [`examples/fixtures/recorded_tool_calls_cassette.json`](examples/fixtures/recorded_tool_calls_cassette.json):
1. **`INC-2026` (`TC-01`):** ثلاث أدوات متوازية في الدورة الأولى ثم تجميع التقرير النهائي في الدورة الثانية (`turns == 2`).
2. **`SELF-CORRECT-30` (`TC-02`):** فشل مزدوج في الدورة الأولى (`downtime_minutes=true` و`service_id="billing-v2"`) ثم تصحيح ذاتي كامل في الدورة الثانية اعتماداً على `error_code` و`hint`.
3. **`AUTH-OWNER-CHECK` (`TC-03`):** استدعاء أداة غير مسجلة (`get_owner_directory`) ثم تعافٍ تلقائي إلى `lookup_service_owner`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ نموذج `EstimateRetryWaitArgs(BaseModel)` صارماً (`ConfigDict(extra="forbid")`) يحوي:
   - `attempt: StrictInt` بمدى `ge=1, le=8` مع حارس صريح يرفض `bool`.
   - `base_seconds: float = Field(default=1.5, gt=0.0, le=30.0)`.
2. طبّق دالة `estimate_retry_wait(args)` التي تحسب `round(args.base_seconds * (2 ** (args.attempt - 1)), 2)` وسجّلها في نسخة من `ToolRegistry` عبر `ToolSpec`.
3. صدّر مخططها عبر `export_openai_tools()` وتأكد من قبول `attempt=3` ورفض `attempt=0` و`attempt=True` برمز `VALIDATION_ERROR`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتيازها بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/tool_calling_dispatcher.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_tool_calling_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `03`

- [ ] تشغيل [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) والتحقق من نجاح السيناريوهات الثلاثة (`TC-01` و`TC-02` و`TC-03`).
- [ ] اجتياز جميع اختبارات [`tests/test_tool_calling_checkpoint.py`](tests/test_tool_calling_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` (`estimate_retry_wait`) في [`notebook.ipynb`](notebook.ipynb) والتحقق من رفض `attempt=True` و`attempt=0`.
- [ ] التحقق من خلو جميع مخططات `OpenAI strict: true` من مفاتيح `default` ومن أي مفاتيح مرافقة لعقدة `$ref`.

[العودة إلى صفحة المحطة](README.md)
