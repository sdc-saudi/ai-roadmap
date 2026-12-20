[المحطة السابقة: استدعاء الأدوات والدوال](../02-tool-function-calling/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: إدارة الحالة والسياق](../04-state-and-context-management/README.md)

# المحطة 03 — واجهات البرمجة ومخططات JSON للأدوات (`APIs & JSON Schemas`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/03-apis-and-json-schemas/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **105 دقائق** (`20 د` مفاهيم وقرارات معمارية + `40 د` تشغيل خادم `FastAPI` وتوليد مخططات OpenAPI + `20 د` اختبار التعارض والحقول الخاطئة + `25 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | [المحطة 02 — استدعاء الأدوات والدوال (`02-tool-function-calling`)](../02-tool-function-calling/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/api_schema_validator.py`](examples/api_schema_validator.py) · [`assignment.md`](assignment.md) · [`tests/test_api_schemas_checkpoint.py`](tests/test_api_schemas_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما ينتقل الوكيل من استدعاء دوال قراءة محلية إلى استدعاء **واجهات برمجية خارجية (`REST APIs`) تُحدث أثراً جانبياً** مثل إنشاء تذاكر دعم أو إرسال إشعارات أو تنفيذ عمليات مالية، تظهر ثلاث مشاكل إنتاجية حقيقية لا تكفي معها الفحوصات اليدوية السطحية:

1. **ازدواجية العقود وانجرافها (`Contract Drift`):** عندما يُكتب عقد الخادم الخلفي (`FastAPI` / `OpenAPI`) في مكان، وتُكتب مخططات أدوات النموذج اللغوي (`OpenAI strict: true` أو `Anthropic input_schema`) يدوياً في مكان آخر، ينحرف المخططان عند أول تعديل على حقل أو قائمة قيم مسموحة (`enum`)، فيستدعي الوكيل الخادم بحمولات مرفوضة.
2. **الأثر الجانبي المكرر عند إعادة المحاولة (`Retry Duplication`):** عند انقطاع الاتصال بعد استلام الخادم لطلب `POST` وقبل وصول الاستجابة إلى الوكيل، يُعيد الوكيل إرسال الطلب نفسه تلقائياً؛ وبدون **مفتاح عدم التكرار (`Idempotency-Key`)** المقترن ببصمة `SHA-256` للحمولة، ينشئ النظام تذاكر أو إشعارات أو خصومات مكررة!
3. **الغموض في رموز استجابة HTTP:** خلط الخادم بين غياب ترويسة عدم التكرار (`400`)، وخطأ بنية JSON Schema أو القيم المنطقية كأرقام (`422`)، وتعارض الحمولة لنفس المفتاح (`409`)، والمورد غير الموجود (`404`)، يمنع الوكيل من اتخاذ قرار سليم بين إعادة المحاولة وتصحيح المعاملات والتصعيد البشري.

بنهاية هذه المحطة ستبني وتختبر خادم أدوات حقيقياً يقوم بما يلي:
- خادم **`FastAPI` فعلي** (`create_support_app()`) بنقاط `POST /v1/tickets` و`GET /v1/tickets/{ticket_id}` و`POST /v1/notifications` يُختبر مباشرة داخل العملية عبر `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` دون أي خادم وهمي.
- عقود **`Pydantic v2` صارمة** (`ConfigDict(extra="forbid")`، و`StrictInt` مع حارس رفض `bool` كعدد صحيح، وقواعد `@model_validator` للتحقق من مهلة التصعيد للحالات الحرجة) ترفض الحقول غير المعلنة والقيم الخارجة عن `enum` برمز `422 Unprocessable Entity`.
- **حماية عدم التكرار ببصمة `SHA-256`:** فرض ترويسة `Idempotency-Key` (`400` عند الغياب، و`201` مع `X-Idempotency-Replayed: false` عند الإنشاء الأول، وإرجاع النتيجة المخزنة مع `X-Idempotency-Replayed: true` دون أي تكرار، و`409 Conflict` عند إعادة استخدام المفتاح لحمولة مختلفة).
- **مولّد مخططات أدوات آلي من `OpenAPI`:** استخراج `app.openapi()` برمجياً وإعادة كتابة مراجع `#/components/schemas/...` إلى `$defs` مستقلة لتوليد أدوات `OpenAI strict: true` و`Anthropic tool_use` من مصدر حقيقة واحد.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة النظام | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **خادم أدوات REST وعقوده** | `FastAPI` + `Pydantic v2` (`ConfigDict(extra="forbid")` + `StrictInt` + `@model_validator`) | `Django Ninja` أو `Litestar` إذا كانت المنصة القائمة مبنية عليهما مسبقاً | بناء مدقق `JSON Schema` يدوي أو استخدام `dict[str, Any]` بلا عقود صارمة |
| **مصدر الحقيقة لمخططات الوكيل** | توليد أدوات الوكيل برمجياً من `app.openapi()` عبر `enforce_openai_strict_schema()` و`export_anthropic_tools_from_app()` | خادم `FastMCP` (المحطة `07`) عندما تُشارك الواجهة نفسها عبر عدة مضيفين | نسخ ولصق مخططات JSON يدوياً بين الخادم وشفرة الوكيل |
| **سلامة عمليات الكتابة (`POST`)** | ترويسة `Idempotency-Key` (وفق مسودة `IETF HTTPAPI`) + مقارنة بصمة `SHA-256` للحمولة القياسية وإرجاع `X-Idempotency-Replayed` | جدول فريد في `PostgreSQL` / `Redis` مع `TTL` في البيئات متعددة النسخ (`Multi-Replica`) | السماح للوكيل بإعادة محاولة `POST` دون مفتاح عدم تكرار أو تجاهل اختلاف الحمولة |
| **دلالات رموز HTTP للوكيل** | فصل واضح بين `400` (ترويسة ناقصة) و`422` (خرق مخطط) و`404` (مورد مفقود) و`409` (تعارض مفتاح) | توحيد بنية الخطأ عبر `RFC 9457 Problem Details` في البوابات المؤسسية الكبرى | إرجاع `200 OK` مع نص خطأ أو `500` عام لكل أخطاء الإدخال |
| **اختبارات الواجهة في CI** | `httpx.AsyncClient` مع `httpx.ASGITransport(app=app)` مباشرة داخل `pytest` | اختبارات عقدية عبر حاويات حية (`Docker Compose`) لقاعدة البيانات قبل النشر | كتابة صفوف قاموس وهمية لا تمر بمسار FastAPI ولا تختبر ترويسات HTTP |

> **متى لا تستخدم بوابة REST كاملة مع `Idempotency-Key`؟ (`When NOT to Use`)**
> لا تُعقّد عمليات **القراءة البحتة (`GET`)** أو الحسابات المحلية عديمة الأثر الجانبي (مثل حساب تعويض `SLA` في المحطة `02`) بإلزام الوكيل بإرسال `Idempotency-Key` وتخزين بصمات `SHA-256`؛ فطلبات `GET` بطبيعتها قابلة للإعادة الآمنة (`Idempotent & Safe`). كما لا يُنصح بتحويل كل نقاط نهاية `OpenAPI` في نظام ضخم يحوي `80` مساراً إلى أدوات نموذج دفعة واحدة؛ بل انتقِ فقط `3–8` عمليات عالية القيمة والملاءمة لمهمة الوكيل حتى لا تتضخم نافذة السياق وتنخفض دقة اختيار الأداة.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    APP["FastAPI app.openapi()"] --> GEN["OpenAPI-to-Tool-Schema Exporter"]
    GEN --> OAI["OpenAI strict=True + Anthropic input_schema"]
    AG["Agent POST /v1/tickets"] --> PYD{"Pydantic v2 Strict Validation"}
    PYD -- "Extra / Enum / Bool / SLA Error" --> E422["422 Unprocessable Entity"]
    PYD -- "Valid Body" --> HDR{"Idempotency-Key Header?"}
    HDR -- "Missing" --> E400["400 Bad Request"]
    HDR -- "Present" --> HASH["Compute Canonical SHA-256"]
    HASH --> LOOK{"Key Already Stored?"}
    LOOK -- "No" --> C201["201 Created (X-Idempotency-Replayed: false)"]
    LOOK -- "Yes + Same SHA-256" --> R201["201 Cached (X-Idempotency-Replayed: true)"]
    LOOK -- "Yes + Different SHA-256" --> E409["409 Conflict"]
```

### 1. رياضيات منع الآثار الجانبية المكررة عبر `Idempotency-Key`

افترض أن وكيلاً ينفّذ عملية كتابة عبر الشبكة، وأن احتمال انقطاع الاتصال أو انتهاء المهلة **بعد** حفظ السجل في الخادم وقبل وصول الرد إلى الوكيل هو $q$ في كل محاولة. إذا أجرى الوكيل حتى $r$ محاولات إعادة (`retries`) دون مفتاح عدم تكرار، فإن احتمال إنشاء سجل واحد مكرر على الأقل هو:

$$P_{\text{dup}}(\text{no key}) = 1 - (1 - q)^{r}$$

أما مع ربط مفتاح `Idempotency-Key` ببصمة `SHA-256` للحمولة وتخزين الاستجابة:

$$P_{\text{dup}}(\text{with Idempotency-Key}) = 0$$

على سبيل المثال، عند $q = 0.03$ ومع $r = 3$ محاولات إعادة، يبلغ خطر التكرار $1 - 0.97^3 \approx 8.73\%$ (أي نحو `873` تذكرة أو إشعار مكرر لكل `10,000` عملية!)، بينما ينخفض إلى `0` تماماً مع طبقة عدم التكرار المقترنة ببصمة `SHA-256`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تكرار التذاكر أو الإشعارات عند بطء الشبكة** | تذكرتان متطابقتان (`TCK-101` و`TCK-102`) للعميل نفسه خلال ثانيتين | غياب `Idempotency-Key` أو إعادة توليد مفتاح عشوائي جديد عند كل إعادة محاولة | تثبيت `Idempotency-Key` لكل عملية منطقية وتخزين بصمة `SHA-256` للتحقق من التطابق |
| **2. إعادة استخدام المفتاح لحمولة معدّلة بصمت** | الوكيل يغيّر `priority` من `high` إلى `low` مع نفس المفتاح فيعود له رد قديم مضلّل | مقارنة المفتاح فقط دون مقارنة بصمة `SHA-256` للحمولة القياسية | حساب `compute_payload_sha256()` وإرجاع `409 Conflict` فور اختلاف البصمة |
| **3. مراجع `#/components/schemas/...` مكسورة في أدوات النموذج** | خطأ `HTTP 400` عند تمرير مخطط OpenAPI خام إلى OpenAI أو Anthropic | اعتماد OpenAPI على قسم مركزي `components/schemas` غير موجود داخل مخطط الأداة المنفردة | إعادة كتابة المراجع برمجياً إلى `$defs` داخلية (`#/$defs/TicketMetadata`) قبل التصدير |
| **4. تمرير حقول غير معلنة أو `bool` كرقم صحيح** | قبول `escalation_hours=true` كساعة واحدة أو تجاهل حقول زائدة مختلقة بصمت | غياب `ConfigDict(extra="forbid")` و`StrictInt` وحارس `bool` في نماذج الطلب | فرض `extra="forbid"` و`StrictInt` وحارس `isinstance(v, bool)` لإرجاع `422` دقيقة |
| **5. غياب التفرقة بين `400` و`422` و`404`** | الوكيل يعيد إرسال طلب `422` كما هو دون تعديل المعاملات | عدم إرجاع رموز HTTP دلالية ورسائل توجيه (`error_code` و`hint`) | تخصيص `400` لترويسة ناقصة، و`422` لخرق المخطط، و`404` لمورد مفقود، و`409` لتعارض المفتاح |
| **6. إشعار مرتبط بتذكرة غير موجودة** | تراكم إشعارات يتيمة تشير إلى `TCK-9999` غير المسجلة | قبول `POST /v1/notifications` دون التحقق المرجعي من وجود `ticket_id` | التحقق من وجود `ticket_id` في المخزن وإرجاع `404 TICKET_NOT_FOUND` مع `hint` واضح |

---

## التطبيق العملي المحلي وفي Colab (`FastAPI ASGI` + `httpx`)

يعمل خادم [`examples/api_schema_validator.py`](examples/api_schema_validator.py) محلياً وفي Google Colab CPU **بشكل فوري وحتمي دون الحاجة لفتح منافذ أو مفاتيح API خارجية**؛ حيث يربط `httpx.AsyncClient` مباشرة بتطبيق `FastAPI` عبر `httpx.ASGITransport(app=app)`:

```bash
# تشغيل عرض FastAPI ASGI والتحقق من رموز 201 / 409 / 400 / 422 / 200 / 404 وتوليد أدوات OpenAPI
PYTHONDONTWRITEBYTECODE=1 python3 examples/api_schema_validator.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_api_schemas_checkpoint.py
```

### توزيع الوقت المقترح (105 دقائق)

1. **القراءة والقرارات المعمارية (20 دقيقة):** فهم دلالات `Idempotency-Key` مع `SHA-256`، ورموز HTTP الخمسة، ومبدأ مصدر الحقيقة الواحد عبر `app.openapi()`.
2. **تشغيل خادم `FastAPI` وتوليد مخططات الأدوات (40 دقيقة):** تنفيذ [`notebook.ipynb`](notebook.ipynb) لتجربة `POST /v1/tickets` و`GET /v1/tickets/{ticket_id}` و`POST /v1/notifications` وفحص الأدوات المصدّرة لصيغتي OpenAI وAnthropic.
3. **اختبار التعارض والأخطاء العدائي (20 دقيقة):** التحقق من رفض `bool` كعدد صحيح، والحقول الزائدة، وتعارض `409`، وغياب المفتاح `400`، وقنوات الإشعار المخالفة `422`.
4. **بوابة إثبات البناء (25 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات قياسية
- [Understanding JSON Schema](https://json-schema.org/understanding-json-schema/) — المرجع القياسي الشامل لقواعد التحقق من البنية والأنواع والنطاقات و`$defs` و`$ref`.
- [FastAPI Official Documentation](https://fastapi.tiangolo.com/) — التوثيق الرسمي لبناء واجهات REST المعتمدة على `Pydantic v2` وتوليد مواصفات `OpenAPI` آلياً.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — مرجع العقود الصارمة (`ConfigDict(extra="forbid")`، و`StrictInt`، ومُدققات `@model_validator`).
- [HTTPX Documentation](https://www.python-httpx.org/) — استخدام `httpx.AsyncClient` و`ASGITransport` لاختبار خوادم ASGI مباشرة داخل العملية.
- [OpenAPI Specification (Latest)](https://spec.openapis.org/oas/latest.html) — المواصفة القياسية لبنية `paths` و`requestBody` و`components/schemas`.
- [IETF Draft — The Idempotency-Key HTTP Header Field](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) — المعيار الهندسي لترويسة `Idempotency-Key` ومعالجة `400` و`409` عند إعادة المحاولة.
- [OpenAI API — Structured Outputs Guide](https://developers.openai.com/api/docs/guides/structured-outputs) — قواعد توافق مخططات JSON Schema التكرارية مع `strict: true`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — تأسيس شامل لمفاهيم REST APIs والترويسات ورموز استجابة HTTP وبنية JSON.
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — شرح عملي متكامل لبناء واجهات FastAPI مع نماذج Pydantic v2 وتوليد OpenAPI.

[المحطة السابقة: استدعاء الأدوات والدوال](../02-tool-function-calling/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: إدارة الحالة والسياق](../04-state-and-context-management/README.md)
