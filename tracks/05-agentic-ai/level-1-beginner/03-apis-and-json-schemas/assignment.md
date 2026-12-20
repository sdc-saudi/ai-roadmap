# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | واجهات البرمجة ومخططات JSON للأدوات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق من خادم `FastAPI` + `Pydantic v2` الصارم مع حماية `Idempotency-Key` ببصمة `SHA-256`، وتوسيع عقد التذكرة بقناة `channel` مقيدة بقائمة `enum`، وتوليد مخططات أدوات متوافقة مع `OpenAI strict: true` و`Anthropic input_schema` من `app.openapi()`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_api_schemas_checkpoint.py`](tests/test_api_schemas_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **إنشاء آمن وإعادة محاولة بلا تكرار** | `201` + `replayed=true` | إنشاء التذكرة أو الإشعار مرة واحدة (`X-Idempotency-Replayed: false`) ثم إعادة الاستجابة المخزنة (`true`) دون زيادة عدد السجلات |
| **كشف تعارض المفتاح وغيابه** | `409` و`400` | إرجاع `400 MISSING_IDEMPOTENCY_KEY` عند غياب الترويسة، و`409 IDEMPOTENCY_KEY_CONFLICT` عند تغيّر بصمة `SHA-256` لنفس المفتاح |
| **صرامة `FastAPI` + `Pydantic v2`** | `422` للخرق | رفض الحقول الإضافية (`extra="forbid"`)، وقيم `bool` في حقول `StrictInt`، والقيم خارج `enum` (مثل `channel="sms"`)، وتجاوز مهلة الحالات `critical` |
| **مصدر حقيقة واحد عبر `OpenAPI`** | `3 / 3 tools` | توليد أدوات `create_support_ticket` و`get_support_ticket` و`send_ticket_notification` لصيغتي `OpenAI strict: true` و`Anthropic input_schema` دون مراجع `#/components/schemas/` مكسورة |
| **التحقق من الموارد المفقودة** | `404` مهيكل | إرجاع `404 TICKET_NOT_FOUND` عند استعلام تذكرة غير مسجلة أو إرسال إشعار لتذكرة غير موجودة |
| **زمن التشغيل داخل العملية** | `< 3s` | اجتياز جميع الاختبارات عبر `httpx.AsyncClient(transport=ASGITransport(app=app))` دون فتح منافذ خارجية |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — مراجعة مصفوفة رموز HTTP وبصمة `SHA-256` (8 دقائق)
افحص [`examples/api_schema_validator.py`](examples/api_schema_validator.py) وتأكد من فهمك الدقيق للمسارات التالية:
1. كيف يضمن `compute_payload_sha256()` تطابق البصمة حتى عند اختلاف ترتيب المفاتيح في `JSON` (`sort_keys=True`)؟
2. لماذا تُسجَّل مفاتيح عدم التكرار بنطاق المسار (`POST:/v1/tickets:<key>` مقابل `POST:/v1/notifications:<key>`)؟
3. كيف تعيد الدالة `_collect_and_rewrite_component_refs()` كتابة `#/components/schemas/TicketMetadata` إلى `#/$defs/TicketMetadata` قبل تمريرها إلى `enforce_openai_strict_schema()`؟

### المهمة 2 — التحقق من قيود قائمة `channel` وعدم التكرار في `POST /v1/notifications` (7 دقائق)
راجع الاختبار `test_post_notifications_channel_enum_idempotency_and_conflict` وتأكد من سلوك القيم التالية لقائمة `channel: Literal["web", "email", "slack"]`:
- قبول `channel="slack"` برمز `201` مع `X-Idempotency-Replayed: false` عند الإرسال الأول و`true` عند الإعادة المطابقة.
- رفض `channel="sms"` برمز `422 Unprocessable Entity` مع ظهور مسار الحقل المخالف `["body", "channel"]`.
- رفض تغيير `channel` من `"slack"` إلى `"email"` بنفس `Idempotency-Key` برمز `409 Conflict`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر: إضافة حقل `channel` مقيد بقائمة `enum` إلى عقد التذكرة (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ نموذج `ChannelTaggedTicketRequest` يرث من `api_mod.TicketCreateRequest` ويضيف حقلاً اختيارياً صارماً `channel: Literal["web", "email", "slack"] = Field(default="web", description="Intake channel of the ticket.")`.
2. تحقق من أن النموذج يقبل `channel="slack"`، ويرفض `channel="sms"` بخطأ `ValidationError` يذكر مسار الحقل `channel`، ويرفض أي حقل إضافي غير معلن.
3. صدّر مخطط `ChannelTaggedTicketRequest` عبر `api_mod.enforce_openai_strict_schema()` وتأكد من وجود `"channel"` داخل قائمة `required` وعدم وجود مفتاح `default` ووجود `enum == ["web", "email", "slack"]`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتيازها بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/api_schema_validator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_api_schemas_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `04`

- [ ] تشغيل [`examples/api_schema_validator.py`](examples/api_schema_validator.py) ومراجعة مصفوفة رموز الاستجابة (`201`، `409`، `400`، `422`، `200`، `404`).
- [ ] اجتياز جميع اختبارات [`tests/test_api_schemas_checkpoint.py`](tests/test_api_schemas_checkpoint.py) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` الخاص بحقل `channel` المقيد بقائمة `enum: ["web", "email", "slack"]` داخل [`notebook.ipynb`](notebook.ipynb).
- [ ] التأكد من بقاء عدد التذاكر والإشعارات ثابتاً (`1`) عند إعادة إرسال نفس الحمولة بنفس `Idempotency-Key`.

[العودة إلى صفحة المحطة](README.md)
