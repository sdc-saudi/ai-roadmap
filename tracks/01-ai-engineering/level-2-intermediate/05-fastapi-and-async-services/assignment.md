# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | خدمات FastAPI والبرمجة غير المتزامنة

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات بناء وتشغيل خدمة `FastAPI` + `Pydantic v2` غير متزامنة بتجمع `httpx.AsyncClient` مشترك داخل `lifespan`، ومحدّد تزامن `asyncio.Semaphore` مع ضغط عكسي `503`، وبث `SSE` حقيقي، وأغلفة أخطاء موحدة `ErrorEnvelope` مختبرة مباشرة عبر `httpx.ASGITransport`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع الفحوص الآلية في [`tests/test_fastapi_checkpoint.py`](tests/test_fastapi_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **دورة حياة التجمع (`Lifespan Pool`)** | `client_creations == 1` + `is_closed == True` | إنشاء عميل `httpx.AsyncClient` مشترك مرة واحدة، وإعادة استخدامه عبر الطلبات، وإغلاقه بنظافة عند الإطفاء |
| **فحص الحياة مقابل الجاهزية** | `/health == 200` و`/ready == 503` عند التدهور | بقاء `/health` سليماً بينما يرفض `/ready` حركة المرور بغلاف `ErrorEnvelope` عند عدم الجاهزية أو `degraded=True` |
| **تقييد التزامن (`Semaphore`)** | `peak_concurrency <= max_concurrency` | عدم تجاوز التزامن الذروي للحد المضبوط مع عودة `active_concurrency` إلى `0` بعد انتهاء الطلبات |
| **الضغط العكسي عند التشبع** | `HTTP 503` + `SERVICE_SATURATED` + `Retry-After` | فشل الطلبات الزائدة سريعاً بغلاف `ErrorEnvelope(retryable=True)` عند امتلاء خانات `Semaphore` |
| **المهلة وعزل أخطاء الدفعة** | `504 UPSTREAM_TIMEOUT` + نجاح العناصر السليمة | عزل عناصر `[SIMULATE_SLOW]` و`[SIMULATE_503]` داخل `/v1/batch-infer` دون تعطيل العناصر السليمة |
| **بث `SSE` والعقود الصارمة** | `text/event-stream` + `422 VALIDATION_ERROR` | بث أحداث `meta/token/done` وتحرير الخانة، ورفض الحقول الإضافية (`extra="forbid"`) بغلاف `422` منظم |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة معمارية `lifespan` و`ErrorEnvelope` (10 دقائق)
افحص [`examples/async_ai_service.py`](examples/async_ai_service.py) و[`examples/fixtures/recorded_upstream_cassette.json`](examples/fixtures/recorded_upstream_cassette.json)، وتأكد من الآتي:
1. كيف ينشئ مدير `lifespan` تجمع `httpx.AsyncClient` مع `httpx.Limits` وناقل `RespxRouterTransport` معزول في الوضع غير المتصل، ثم يستدعي `await client.aclose()` داخل `finally`.
2. لماذا يستخدم `running_asgi_client()` مدير `app.router.lifespan_context(app)` مع `httpx.ASGITransport(app=app)`.
3. كيف تضمن معالجات `RequestValidationError` و`ServiceAPIError` إرجاع `ErrorEnvelope` موحد مع ترويسة `X-Request-ID`.

### المهمة 2 — التحقق من مصفوفة الضغط العكسي والأعطال (15 دقيقة)
تحقق من تغطية الحالات الحرجة التالية في [`tests/test_fastapi_checkpoint.py`](tests/test_fastapi_checkpoint.py):

| الحالة | الإعداد أو الإدخال | النتيجة المتوقعة |
| :--- | :--- | :--- |
| **1. تشبع `Semaphore`** | `max_concurrency=1` مع `acquire_timeout_s=0.015` و3 طلبات متزامنة | حصول الطلب الزائد على `503` (`SERVICE_SATURATED`) مع `Retry-After` وبقاء `active_concurrency == 0` |
| **2. انتهاء مهلة المزوّد** | `[SIMULATE_SLOW]` مع `timeout_s=0.03` | إرجاع `504` (`UPSTREAM_TIMEOUT`) وتحرير الخانة فوراً للطلب التالي |
| **3. دفعة مختلطة الأعطال** | `/v1/batch-infer` تضم 3 عناصر سليمة + عنصر `[SIMULATE_SLOW]` + عنصر `[SIMULATE_503]` | إرجاع `200 OK` مع `succeeded == 3` و`failed == 2` وحالة محددة لكل عنصر |
| **4. حقل زائد غير معرّف** | إرسال `{"prompt": "valid", "undeclared_field": 123}` إلى `/v1/infer` | إرجاع `422` بغلاف `ErrorEnvelope(error_code="VALIDATION_ERROR", retryable=False)` |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ تطبيق خدمة عبر `create_async_ai_app` بحد تزامن `max_concurrency=2` ومهلة حجز `acquire_timeout_s=0.02` وتأخير `offline_upstream_delay_s=0.08`.
2. أطلق `5` طلبات `/v1/infer` متزامنة عبر `asyncio.gather`، وتحقّق من أن عدد الطلبات الناجحة (`200`) والطلبات المرفوضة بالضغط العكسي (`503`) يساوي `5`، وأن `peak_concurrency <= 2` و`rejected_backpressure_total >= 1`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الفحوص بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/async_ai_service.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_fastapi_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال إلى المحطة 05b

- [ ] تشغيل [`examples/async_ai_service.py`](examples/async_ai_service.py) والتأكد من إغلاق تجمع `httpx.AsyncClient` بنظافة بعد الخروج من `lifespan`.
- [ ] اجتياز جميع اختبارات [`tests/test_fastapi_checkpoint.py`](tests/test_fastapi_checkpoint.py) (`10/10`) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] التحقق من الفرق العملي بين `/health` و`/ready` عند تفعيل وضع التدهور (`degraded=True`).

[العودة إلى صفحة المحطة](README.md)
