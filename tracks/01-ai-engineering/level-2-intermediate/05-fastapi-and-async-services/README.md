[مشروع المستوى المبتدئ: مساعد ذكي بمخرجات مهيكلة](../../level-1-beginner/project-ai-assistant-structured-output/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات](../05b-provider-gateways-prompt-caching-and-tool-calling/README.md)

# خدمات FastAPI والبرمجة غير المتزامنة (`Lifespan Pool`، `Semaphore Backpressure`، `SSE` & `ErrorEnvelope`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/05-fastapi-and-async-services/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` قرارات معمارية + `45 د` بناء خدمة `FastAPI` وتجربة `lifespan` و`Semaphore` في Colab + `30 د` اختبار الضغط العكسي و`SSE` وعزل أخطاء الدفعات + `35 د` بوابة `pytest`) |
| **المتطلبات السابقة** | إتمام مشروع المستوى المبتدئ ([`project-ai-assistant-structured-output`](../../level-1-beginner/project-ai-assistant-structured-output/README.md)) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest-asyncio` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/async_ai_service.py`](examples/async_ai_service.py) · [`examples/fixtures/recorded_upstream_cassette.json`](examples/fixtures/recorded_upstream_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_fastapi_checkpoint.py`](tests/test_fastapi_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

خدمات الذكاء الاصطناعي الإنتاجية تختلف عن خدمات `CRUD` التقليدية في جانب جوهري واحد: **الانتظار الشبكي الطويل (`I/O-Bound Tail Latency`)**. استدعاء نموذج لغوي واحد قد يستغرق `0.8s–12s`، بينما يظل المعالج (`CPU`) شبه خامل طوال فترة انتظار استجابة المزوّد.

في البيئات الحقيقية تنهار خدمات `FastAPI` الساذجة عبر أربع نقاط فشل متكررة:
1. **إنشاء عميل `httpx.AsyncClient` جديد لكل طلب:** يُهدر مئات الميلي ثانية في مصافحات `TCP/TLS` المتكررة، ويستنزف مقابس النظام (`File Descriptor Exhaustion`) تحت الحمل العالي بدلاً من مشاركة تجمع اتصالات واحد عبر مدير دورة الحياة (`lifespan`).
2. **التزامن غير المقيد (`Unbounded Fan-Out`):** تمرير `100` طلب إلى `asyncio.gather()` دفعة واحدة دون سقف `asyncio.Semaphore` ومهلة حجز (`acquire_timeout_s`) يُغرق مزوّد النماذج بأخطاء `429` ويُراكم طلبات معلّقة في الذاكرة حتى يتعطل الخادم (`OOM`).
3. **الخلط بين فحص الحياة (`Liveness`) وفحص الجاهزية (`Readiness`):** إرجاع `200 OK` ثابت من مسار واحد دون فحص حالة تجمع الاتصالات أو راية التدهور (`degraded`) يجعل موازن الأحمال (`Load Balancer` أو `Kubernetes`) يوجّه حركة المرور إلى نسخة غير جاهزة أو معزولة.
4. **استجابات خطأ غير متسقة:** خلط صيغة أخطاء التحقق الافتراضية (`422`) مع رسائل `503` و`504` عشوائية يمنع العملاء والواجهات الأمامية من التمييز البرمجي بين الخطأ القابل لإعادة المحاولة (`retryable=True`) والخطأ الدائم في الإدخال (`retryable=False`).

بنهاية هذه المحطة ستبني وتختبر خدمة مصغّرة حقيقية مبنية على **`FastAPI` + `Pydantic v2`** (`extra="forbid"`) تتضمن:
- مدير **`lifespan`** يهيّئ عميل **`httpx.AsyncClient`** مشتركاً بحدود اتصالات صريحة (`httpx.Limits`)، ويعيد استخدامه عبر جميع الطلبات، ثم يغلقه بنظافة عند الإطفاء.
- محدّد تزامن **`asyncio.Semaphore`** مع مقاييس حية (`active_concurrency`، `peak_concurrency`، `rejected_backpressure_total`) وإرجاع ضغط عكسي فوري **`HTTP 503`** مع ترويسة `Retry-After` عند التشبع.
- خمس نقاط نهاية حقيقية: `/health` (حياة العملية)، و`/ready` (جاهزية التجمع ووضع التدهور)، و`/v1/infer` (استدلال مفرد غير متزامن)، و`/v1/batch-infer` (توازي مضبوط عبر `asyncio.gather` مع عزل أخطاء كل عنصر)، و`/v1/stream` (بث `SSE` حقيقي عبر `StreamingResponse`).
- غلاف أخطاء موحّد **`ErrorEnvelope`** (`request_id`، `error_code`، `message`، `retryable`) عبر معالجات استثناءات `FastAPI` مع ترويسة التتبع `X-Request-ID`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة الخدمة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إطار الويب والعقود** | **`FastAPI` + `Pydantic v2`** مع `ConfigDict(extra="forbid")` ومعالجات أخطاء موحدة (`ErrorEnvelope`) | **`Litestar`** للفرق التي تعتمد حقن التبعيات الطبقي مسبقاً، أو **`gRPC`** للاتصال الداخلي الثنائي عالي الكثافة | قبول `dict[str, Any]` غير متحقق منه، أو ترك مسارات معلّقة (`# @app.post`) بلا اختبار ASGI حقيقي |
| **تجمع اتصالات HTTP** | عميل **`httpx.AsyncClient`** واحد لكل عملية عامل (`Worker`) يُنشأ ويُغلق داخل `lifespan` مع `httpx.Limits` | عميل `SDK` الرسمي إذا كان مبنياً فوق `httpx.AsyncClient` مشترك وقابل للإغلاق في `lifespan` | فتح `async with httpx.AsyncClient()` داخل دالة المسار عند كل طلب جديد |
| **ضبط التزامن والضغط العكسي** | **`asyncio.Semaphore`** + مهلة حجز (`acquire_timeout_s`) تُرجع **`503` + `Retry-After`** عند التشبع | قوائم انتظار موزعة (`Redis` / `NATS` / `SQS`) للدفعات الكبيرة غير المتزامنة التي تتجاوز `30` ثانية | طوابير غير محدودة داخل ذاكرة العملية، أو استدعاء `time.sleep` و`requests` داخل `async def` |
| **فحوصات التشغيل** | فصل **`GET /health`** (بقاء العملية حية) عن **`GET /ready`** (جاهزية التجمع وعدم التدهور) | إضافة مسار `/metrics` لنظام `Prometheus` في المحطات الإنتاجية اللاحقة | دمج الفحصين في مسار واحد يقتل الحاوية (`Restart Loop`) لمجرد تعطل مزوّد خارجي مؤقت |
| **الاختبار الحتمي** | **`httpx.AsyncClient(transport=httpx.ASGITransport(app=app))`** مع دخول صريح إلى `app.router.lifespan_context(app)` وناقل **`respx`** معزول | `TestClient` المتزامن فقط في اختبارات دخانية صغيرة غير متزامنة | اختبارات تعتمد على مفاتيح حية في `CI`، أو تعديل شامل على `httpx` يكسر عزل الاختبارات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم نقاط `FastAPI` تفاعلية (`HTTP Request/Response`) مع `asyncio.gather` داخل الذاكرة لمعالجة وظائف دفعات ضخمة (`10,000+` مستند أو فهرسة ليلية) أو مهام ثقيلة مقيدة بالمعالج (`CPU-Bound` مثل ترميز الفيديو أو تشغيل نموذج محلي ثقيل داخل نفس حلقة الأحداث). في المهام الطويلة، اعتمد طابور مهام غير متزامن (`Worker Queue` مثل `ARQ` / `Celery` / `Temporal` أو واجهات `Batch API` للمزودين) مع تخزين الحالة في قاعدة بيانات، وافصل عمليات المعالج الثقيلة في `ProcessPoolExecutor` أو خدمة استدلال مستقلة (`vLLM`).

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    CLI["Client / ASGI Test Runner"] --> MW["Middleware: Attach X-Request-ID"]
    MW --> VAL{"Strict Pydantic v2<br/>extra='forbid'?"}
    VAL -- "Invalid Payload" --> E422["HTTP 422 ErrorEnvelope<br/>(retryable=False)"]
    VAL -- "Valid" --> READY{"Pool Open &<br/>not degraded?"}
    READY -- "No" --> E503R["HTTP 503 ErrorEnvelope<br/>(SERVICE_NOT_READY)"]
    READY -- "Yes" --> SEM{"Acquire asyncio.Semaphore<br/>within acquire_timeout_s?"}
    SEM -- "Saturated" --> E503S["HTTP 503 ErrorEnvelope<br/>(SERVICE_SATURATED + Retry-After)"]
    SEM -- "Slot Granted" --> POOL["Shared Lifespan httpx.AsyncClient<br/>(Live API OR Isolated respx Cassette)"]
    POOL -- "Timeout" --> E504["HTTP 504 ErrorEnvelope<br/>(UPSTREAM_TIMEOUT, release slot)"]
    POOL -- "200 OK" --> OUT["200 JSON (/v1/infer, /v1/batch-infer)<br/>or SSE StreamingResponse (/v1/stream)"]
```

### 1. قانون ليتل (`Little's Law`) وحد التزامن الآمن

يربط قانون ليتل بين متوسط عدد الطلبات الجارية داخل الخدمة ($L$) ومعدل وصول الطلبات ($\lambda$ بالطلب في الثانية) ومتوسط زمن الاستجابة ($W$ بالثانية):

$$L = \lambda \cdot W$$

إذا كان سقف **`asyncio.Semaphore`** هو $C_{\max}$، فإن الحد الأعلى لمعدل الإنتاجية المستقر (`Throughput Ceiling`) الذي تتحمله الخدمة قبل بدء الضغط العكسي (`503 SERVICE_SATURATED`) هو:

$$\lambda_{\max} = \frac{C_{\max}}{W}$$

فمثلاً إذا كان متوسط استجابة المزوّد $W = 1.5\text{ s}$ وضبطت $C_{\max} = 12$، فإن هذه العملية تخدم حتى $\lambda_{\max} = 8\text{ req/s}$ بثبات؛ وأي تدفق أعلى يُرفض بسرعة وبأمان عبر `503` لحماية زمن استجابة الطلبات المقبولة بدلاً من انهيار العملية بالكامل.

### 2. زمن معالجة الدفعة والتسارع المقيّد باستخدام `Semaphore`

عند معالجة دفعة من $N$ طلبات عبر `/v1/batch-infer` بزمن متوسط $\bar{t}$ لكل طلب وبحد تزامن فعّال $C = \min(C_{\text{req}}, C_{\max})$، ينخفض الزمن الكلي من التنفيذ المتسلسل $T_{\text{seq}} = N \cdot \bar{t}$ إلى:

$$T_{\text{batch}}(N, C) \approx \left\lceil \frac{N}{C} \right\rceil \cdot \bar{t} + \epsilon_{\text{overhead}}, \qquad \text{Speedup} = \frac{T_{\text{seq}}}{T_{\text{batch}}} \le C$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان تفعيل `lifespan` في اختبارات ASGI** | `/ready` يعيد `503 POOL_NOT_READY` و`app.state.http_client` قيمته `None` داخل الاختبار | ناقل `httpx.ASGITransport` لا يشغّل أحداث `startup/shutdown` تلقائياً | استخدام `async with app.router.lifespan_context(app):` (عبر `running_asgi_client`) في الاختبارات |
| **2. تجميد حلقة الأحداث (`Event Loop Blocking`)** | ارتفاع مفاجئ في `p99` لمسار `/health` إلى `2s+` أثناء معالجة `/v1/infer` | استدعاء `time.sleep` أو `requests.post` المتزامن داخل مسار `async def` | الالتزام التام بعمليات غير متزامنة (`httpx.AsyncClient`، `await asyncio.sleep`) أو نقل الكود الحاجب إلى `def` |
| **3. تسريب خانة `Semaphore` عند فشل البث أو المهلة** | تعليق جميع الطلبات اللاحقة برمز `503` رغم توقف الحمل تماماً | حجز `semaphore.acquire()` قبل `StreamingResponse` دون `try ... finally: release()` | تحرير الخانة داخل كتلة `finally` في مولّد `SSE` وفي أي مسار خطأ يسبق إرجاع `StreamingResponse` |
| **4. سقوط دفعة كاملة بسبب عنصر واحد تالف** | فشل `/v1/batch-infer` بالكامل برمز `500` عند انتهاء مهلة عنصر واحد من `10` | إطلاق `asyncio.gather(*tasks)` دون عزل الاستثناءات لكل عنصر على حدة | التقاط أخطاء كل عنصر وتحويلها إلى `BatchItemResult(status="timeout" \| "upstream_error")` داخل الدفعة |
| **5. استنزاف مقابس النظام (`Socket Exhaustion`)** | ظهور `Too many open files` أو بطء شديد تحت ضغط معتدل | إنشاء `httpx.AsyncClient()` جديد في كل طلب بدلاً من تجمع مشترك | تهيئة عميل واحد في `lifespan` مع `httpx.Limits(max_connections, max_keepalive_connections)` وإغلاقه في `finally` |
| **6. إعادة تشغيل متكررة للحاوية عند عطل المزوّد** | `Kubernetes` يقتل الحاوية كل `30s` (`CrashLoopBackOff`) رغم سلامة الخادم | فحص المزوّد الخارجي داخل `/health` (Liveness) بدلاً من `/ready` (Readiness) | إبقاء `/health` خفيفاً لقياس حياة العملية فقط، وحصر فحص التجمع والتدهور في `/ready` |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

تعمل الخدمة بوضعين صريحين دون أي التباس:
- **الوضع الحي (`MODE=LIVE_API`):** عند توفير `OPENAI_API_KEY` عبر `Colab Secrets` (`google.colab.userdata`) أو متغيرات البيئة وتمرير `force_offline=False`، يربط `lifespan` العميل المشترك `httpx.AsyncClient` مباشرةً بنقطة `https://api.openai.com/v1/responses`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يُركّب `respx.MockRouter` معزولاً عبر `RespxRouterTransport` داخل عميل `httpx.AsyncClient` المشترك لقراءة الاستجابات المسجلة من [`examples/fixtures/recorded_upstream_cassette.json`](examples/fixtures/recorded_upstream_cassette.json) مع محاكاة زمن الشبكة وأعطال `[SIMULATE_SLOW]` و`[SIMULATE_503]` بدقة تامة ودون أي مكالمات خارجية.

```bash
# تشغيل العرض التطبيقي (lifespan + /health + /ready + /v1/infer + /v1/batch-infer + /v1/stream + 422)
PYTHONDONTWRITEBYTECODE=1 python3 examples/async_ai_service.py

# تشغيل بوابة اختبارات إثبات البناء (10 اختبارات ASGI حقيقية)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_fastapi_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القراءة والقرارات المعمارية (25 دقيقة):** استيعاب `lifespan`، وقانون ليتل لحساب `max_concurrency`، والفرق بين `/health` و`/ready`، ومتى تتجنب `FastAPI` للدفعات الضخمة.
2. **تشغيل الخدمة المصغّرة في Colab (45 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لفحص إعادة استخدام تجمع `httpx.AsyncClient`، ومقارنة الدفعة المتسلسلة مقابل التوازي المضبوط عبر `Semaphore`.
3. **تجارب الضغط العكسي و`SSE` والأخطاء (30 دقيقة):** إشباع `Semaphore` لمراقبة `503 SERVICE_SATURATED`، وحقن `[SIMULATE_SLOW]` و`[SIMULATE_503]` داخل `/v1/batch-infer`، واستهلاك بث `/v1/stream`.
4. **بوابة إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في الدفتر وخطوات [`assignment.md`](assignment.md) واجتياز `pytest -v tests/test_fastapi_checkpoint.py` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [FastAPI — Concurrency and async / await](https://fastapi.tiangolo.com/async/) — المرجع الرسمي للتمييز الدقيق بين `async def` و`def` وحلقة الأحداث في FastAPI.
- [FastAPI — Lifespan Dependencies & Startup/Shutdown](https://fastapi.tiangolo.com/advanced/lifespan/) — إدارة الموارد المشتركة مثل تجمعات `httpx.AsyncClient` عند الإقلاع والإطفاء.
- [FastAPI — Handling Errors & Custom Exception Handlers](https://fastapi.tiangolo.com/tutorial/handling-errors/) — تخصيص معالجات `RequestValidationError` وبناء أغلفة أخطاء موحدة.
- [FastAPI — Async Tests (HTTPX ASGITransport)](https://fastapi.tiangolo.com/advanced/async-tests/) — اختبار نقاط FastAPI غير المتزامنة مباشرة عبر `httpx.AsyncClient` و`ASGITransport`.
- [HTTPX — Resource Limits & Connection Pooling](https://www.python-httpx.org/advanced/resource-limits/) — ضبط `httpx.Limits` لإدارة اتصالات `keepalive` والحد الأقصى للاتصالات المتزامنة.
- [Python `asyncio` — Synchronization Primitives (`Semaphore`)](https://docs.python.org/3/library/asyncio-sync.html) — المرجع الرسمي لأداة `asyncio.Semaphore` لضبط التزامن الآمن.
- [RESPX — Deterministic HTTPX Mocking & Recorded Cassettes](https://lundberg.github.io/respx/) — توثيق توجيه طلبات `httpx` وتسجيل الاستجابات الحتمية في الاختبارات.

### مراجع مرئية اختيارية (تعمق إضافي خارج وقت المحطة)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN — مرجع عملي لبناء خدمات FastAPI والعقود البرمجية)*.
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN — أساسيات REST وتصميم نقاط النهاية وحالات HTTP)*.

[مشروع المستوى المبتدئ: مساعد ذكي بمخرجات مهيكلة](../../level-1-beginner/project-ai-assistant-structured-output/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات](../05b-provider-gateways-prompt-caching-and-tool-calling/README.md)
