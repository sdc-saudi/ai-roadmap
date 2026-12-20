[المحطة السابقة: مجموعات التقييم واختبارات التراجع](../03b-evaluation-datasets-and-regression/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: مساعد ذكي بمخرجات مهيكلة](../project-ai-assistant-structured-output/README.md)

# تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء (`SSE Streaming`, `TTFT`, `Retries` & `Circuit Breaker`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/04-ai-ux-and-error-handling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` مفاهيم البث والمتانة + `40 د` تجربة خادم `FastAPI SSE` وقياس `TTFT/ITL` في Colab + `25 د` حقن أعطال `429/503/401` والإلغاء + `30 د` بوابة `pytest`) |
| **المتطلبات السابقة** | المخرجات المهيكلة (`03`) ومجموعات التقييم واختبارات التراجع (`03b`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `httpx>=0.27`، `tenacity>=9.0`، `pydantic>=2.9`، `pytest-asyncio` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/resilient_ai_ux.py`](examples/resilient_ai_ux.py) · [`examples/fixtures/sse_scenarios.json`](examples/fixtures/sse_scenarios.json) · [`assignment.md`](assignment.md) · [`tests/test_ux_resilience_checkpoint.py`](tests/test_ux_resilience_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

استدعاء النماذج اللغوية الكبيرة يختلف جذرياً عن استعلام قاعدة بيانات يستغرق `15ms`: مرحلة تجهيز السياق (`Prefill`) قد تستغرق `0.3s–1.5s`، وتوليد `400` رمز قد يستغرق `5–12` ثانية كاملة، كما أن واجهات المزودين تخضع لحدود معدل صارمة (`429 Rate Limit`) وانقطاعات عابرة (`503 Service Unavailable`).

تفشل التطبيقات الساذجة هنا بثلاث طرق متكررة في الإنتاج:
1. **قياس زمن الاستجابة الكلي بدلاً من `TTFT`:** تجميع البث في قائمة (`list(stream)`) قبل قراءة المؤقت يُخفي بطء أول رمز ويُضلّل لوحات المراقبة.
2. **عواصف إعادة المحاولة (`Retry Storms`):** إعادة المحاولة فوراً دون تراجع أسي مع تشويش عشوائي (`Exponential Backoff + Full Jitter`)، أو الأسوأ: إعادة محاولة أخطاء العميل الدائمة مثل `400` و`401` التي لن تنجح أبداً وتُضاعف استهلاك الحصص.
3. **إهدار موارد الخادم عند إلغاء المستخدم:** حين يضغط المستخدم زر «إيقاف التوليد» أو يغلق المتصفح، يستمر الخادم الخلفي في دفع تكلفة رموز لا يراها أحد إذا لم يلتقط `asyncio.CancelledError` ويغلق الاتصال فوراً.

بنهاية هذه المحطة ستبني وتختبر بوابة بث حقيقية باستخدام `FastAPI` (`StreamingResponse` بصيغة `text/event-stream`) مع عميل `httpx.AsyncClient` يجمع بين:
- قياس حقيقي منفصل لكل من **`TTFT`** (زمن أول رمز) و**`ITL / TPOT`** (الزمن بين الرموز المتتالية) والزمن الكلي.
- إعادة محاولة آمنة عبر `tenacity` (`wait_exponential_jitter`) مقتصرة حصراً على الأخطاء العابرة (`429` و`503` و`504` وانقطاع الشبكة) مع رفض فوري لأخطاء `400` و`401`.
- آلة حالات صريحة لقاطع الدائرة (`CircuitBreaker`: `CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) تحوّل الطلبات فوراً إلى المزوّد الاحتياطي عند تكرار الأعطال دون استدعاء المزوّد المتعطل.
- إيقاف نظيف للبث (`Graceful Cancellation`) وترجمة آمنة لأكواد الخطأ إلى رسائل عربية واضحة دون تسريب أي تفاصيل داخلية.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة النظام | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **بروتوكول البث** | **Server-Sent Events (`SSE` / `text/event-stream`)** عبر `FastAPI StreamingResponse` | **WebSockets** فقط في التفاعل الصوتي اللحظي ثنائي الاتجاه (`Realtime Audio`) | انتظار اكتمال النص كاملاً في واجهات المحادثة الطويلة، أو استخدام `Polling` دوري |
| **عميل HTTP غير المتزامن** | **`httpx.AsyncClient`** مع مهل منفصلة (`connect`, `read`, `write`) وناقل `StreamingASGITransport` المخصص للاختبار الحتمي المتدفق | `aiohttp` في الخدمات عالية التزامن المبنية عليه مسبقاً | استخدام `requests` المتزامن داخل دوال `async def` مما يجمّد حلقة الأحداث (`Event Loop`) |
| **سياسة إعادة المحاولة** | **`tenacity`** مع تراجع أسي وتشويش كامل (`wait_exponential_jitter`) واحترام ترويسة `Retry-After` لأخطاء `429/503` فقط | إعادة المحاولة المدمجة في `SDK` الرسمي مع ضبط `max_retries=2` فوق طبقة بوابة موحدة | إعادة محاولة `400/401/422`، أو استخدام مهلة ثابتة متزامنة تسبب قطيعاً متدافعاً (`Thundering Herd`) |
| **حماية الانهيار المتتابع** | **قاطع دائرة (`Circuit Breaker`)** ثلاثي الحالات + مسار احتياطي (`Fallback`) لنموذج أصغر أو رد مخزّن | تخفيض تدريجي للميزة (`Graceful Degradation`) بتعطيل الملخص التوليدي وعرض نتائج البحث فقط | ترك مئات الطلبات تنتظر `30s` أمام مزوّد متعطل حتى تنفد اتصالات الخادم (`Worker Exhaustion`) |
| **إلغاء الطلب** | فحص `request.is_disconnected()` ومعالجة `asyncio.CancelledError` لإغلاق تدفق المزوّد فوراً | ربط إشارة `AbortController` في الواجهة الأمامية مباشرة بنهاية `SSE` | تجاهل انقطاع العميل والاستمرار بدفع كلفة التوليد في الخلفية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُعقّد النظام ببث `SSE` جزئي في مسارات المعالجة الخلفية غير التفاعلية (`Batch Jobs`)، ولا في استخراج كائنات `JSON` صارمة صغيرة (`< 150` رمزاً) يحتاج الكود فيها للتحقق الكامل عبر `Pydantic` قبل اتخاذ إجراء برمجي (مثل استدعاء بوابة دفع أو تحديث قاعدة بيانات). في تلك الحالات يكون الطلب غير المتدفق مع `Structured Outputs` ومهلة واضحة أبسط وأكثر أماناً، مع الإبقاء على `tenacity` و`Circuit Breaker`.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    REQ["Client Request (httpx.AsyncClient)"] --> CB{"Circuit Breaker<br/>State?"}
    CB -- "OPEN (within cooldown)" --> FB["Fast-Fail to Fallback SSE"]
    CB -- "CLOSED / HALF_OPEN" --> RETRY["Tenacity AsyncRetrying<br/>(429 / 503 / Timeout ONLY)"]
    RETRY -- "400 / 401 Permanent" --> FAIL["Immediate Safe Arabic Error<br/>(0 retries, Circuit stays CLOSED)"]
    RETRY -- "200 text/event-stream" --> SSE["FastAPI StreamingResponse"]
    SSE --> MET["Measure TTFT at Token #1<br/>+ ITL/TPOT on Tokens 2..N"]
    MET -- "Client Cancel / Disconnect" --> CANCEL["Catch CancelledError<br/>Return Partial + Close Upstream"]
    RETRY -- "Retries Exhausted" --> TRIP["Record Failure -> Trip OPEN<br/>Route to Fallback SSE"]
    TRIP --> FB
```

### 1. الفصل الرياضي بين `TTFT` و`ITL` و`TPOT`

إذا أُرسل الطلب عند اللحظة $t_0$ ووصلت الرموز $k = 1, 2, \dots, N$ عند اللحظات $t_1, t_2, \dots, t_N$، فإن مؤشرات تجربة المستخدم تُعرّف بدقة كما يلي:

$$\text{TTFT} = (t_1 - t_0) \times 1000 \text{ ms}$$

$$\text{ITL}_k = (t_k - t_{k-1}) \times 1000 \text{ ms} \quad (k \ge 2), \qquad \text{TPOT} = \frac{t_N - t_1}{\max(N - 1,\, 1)} \times 1000 \text{ ms}$$

$$\text{Total Latency} = \text{TTFT} + (N - 1) \cdot \text{TPOT}$$

في البث الصحيح يكون دائماً $\text{TTFT} < \text{Total Latency}$؛ أما إذا طُبق التجميع المسبق `list(stream)` قبل القياس فسينهار المقياس وتصبح قيمة `TTFT` مساوية للزمن الكلي.

### 2. التراجع الأسي مع التشويش الكامل (`Exponential Backoff with Full Jitter`)

لمنع تزامن آلاف العملاء على إعادة الإرسال في الثانية نفسها بعد عطل `429` أو `503`، يُختار زمن الانتظار في المحاولة $n$ عشوائياً ضمن مجال يتسع أسياً:

$$w_n \sim \text{Uniform}\!\left(0,\; \min\!\left(w_{\max},\; w_0 \cdot 2^{n-1}\right)\right)$$

تُظهر قياسات أنظمة الإنتاج أن التشويش الكامل (`Full Jitter`) يخفض ذروة الحمل عند التعافي بأكثر من `50%` مقارنة بالتراجع الأسي الثابت.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. قياس `TTFT` المغلوط** | `ttft_ms` يطابق `total_latency_ms` دائماً (`4200ms` لكليهما) | استهلاك كامل المولد عبر `list()` أو `await resp.aread()` قبل تسجيل الزمن | تسجيل `t_first_token` داخل حلقة `async for line in response.aiter_lines()` عند أول إطار `token` فقط |
| **2. إعادة محاولة أخطاء `401/400`** | ثلاث محاولات فاشلة لكل طلب خاطئ وتأخير زائد بلا جدوى | استخدام شرط إعادة عام `retry_if_exception_type(Exception)` دون تصفية الكود | حصر `retry_if_exception` على `TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}` وأخطاء الشبكة |
| **3. استنزاف الخادم أثناء عطل المزوّد** | ارتفاع `p99` إلى `30s` وتراكم مئات الطلبات المعلقة | إرسال كل طلب جديد للمزوّد المتعطل رغم فشل آخر `20` طلباً | تفعيل `CircuitBreaker` يفتح الدائرة (`OPEN`) بعد `failure_threshold` ويحوّل فوراً للاحتياطي |
| **4. التدافع عند عودة المزوّد (`Half-Open Storm`)** | سقوط المزوّد مجدداً فور انتهاء مهلة التهدئة `cooldown_s` | السماح لكل الطلبات المتزامنة بالمرور في حالة `HALF_OPEN` | تقييد `HALF_OPEN` بطلب استكشافي واحد فقط (`_half_open_probe_in_flight`) قبل إغلاق الدائرة |
| **5. تسريب تفاصيل داخلية للمستخدم** | ظهور `node-eu-3` أو مفاتيح أو `Stack Trace` في واجهة المحادثة | تمرير نص استثناء `HTTPException` أو `SDK` مباشرة للعميل | ترجمة كافة الأكواد عبر `map_error_to_user_message()` وتسجيل التفاصيل الداخلية في السجلات المقيّدة فقط |
| **6. تجاهل إلغاء العميل في منتصف البث** | استمرار الفوترة وارتفاع استخدام `CPU` بعد ضغط المستخدم على «إيقاف» | غياب فحص `request.is_disconnected()` ومعالجة `asyncio.CancelledError` | إغلاق `httpx.AsyncClient.stream` فوراً عند الإلغاء والتقاط `CancelledError` في مولّد `FastAPI` |
| **7. فخ التجميع الصامت في `httpx.ASGITransport`** | نجحت الاختبارات المحلية لكن `TTFT` ظهر مساوياً للزمن الكلي `120ms` | ينتظر `httpx.ASGITransport` اكتمال تطبيق `ASGI` بالكامل قبل إرجاع جسم الاستجابة | استخدام ناقل بث متزامن مع `asyncio.Queue` (`StreamingASGITransport`) أو خادم `uvicorn` محلي لقياس `TTFT` و`ITL` بدقة |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود المرفق بوضعين واضحين دون أي مواربة:
- **الوضع الحي (`LIVE_API`):** عند توفير `OPENAI_API_KEY` عبر `Colab Secrets` (`google.colab.userdata`) أو متغيرات البيئة، يتصل `LiveOpenAISSEClient` بنقطة `POST /v1/responses` مع `stream=True` عبر `httpx.AsyncClient` ويقيس `TTFT` و`ITL` الفعليين.
- **الوضع الحتمي المحلي (`OFFLINE_LOCAL_ASGI_SSE`):** يُشغّل تطبيق `FastAPI` حقيقياً (`create_sse_gateway_app`) يبث إطارات `text/event-stream` عبر ناقل `StreamingASGITransport` (مبني على `httpx.AsyncBaseTransport` و`asyncio.Queue` لبث الرموز تدريجياً دون التجميع المسبق الموجود في `httpx.ASGITransport`) دون أي مكالمات شبكية خارجية — مخصص لتجربة البث وحقن الأعطال واختبارات `pytest` في التكامل المستمر (`CI`).

```bash
# تشغيل العرض التطبيقي (بث SSE حقيقي + استرداد 429 + قاطع دائرة + إلغاء)
PYTHONDONTWRITEBYTECODE=1 python3 examples/resilient_ai_ux.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ux_resilience_checkpoint.py
```

### توزيع الوقت المقترح (120 دقيقة)

1. **القراءة والقرارات المعمارية (25 دقيقة):** استيعاب الفرق بين `TTFT` و`TPOT`، ومتى تتجنب البث، وآلية `Full Jitter` وحالات قاطع الدائرة.
2. **تشغيل خادم `FastAPI SSE` في Colab (40 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لمقارنة قياس `TTFT` الصحيح مقابل خطأ التجميع المسبق (`list()`)، وحساب `ITL` و`tokens/sec`.
3. **حقن الأعطال والإلغاء (25 دقيقة):** اختبار تعافي `429` عبر `tenacity`، وعدم إعادة محاولة `400/401`، ودورة `CLOSED -> OPEN -> HALF_OPEN -> CLOSED`، والإلغاء في منتصف البث.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر وخطوات [`assignment.md`](assignment.md) واجتياز `pytest -v tests/test_ux_resilience_checkpoint.py` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI API — Streaming Responses Guide](https://developers.openai.com/api/docs/guides/streaming-responses) — المرجع الرسمي لأحداث `SSE` (`response.output_text.delta`) وإدارة تدفق الاستجابات.
- [FastAPI Documentation — StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/) — بناء نقاط بث غير متزامنة باستخدام `StreamingResponse` بصيغة `text/event-stream`.
- [HTTPX — Async Support & Streaming](https://www.python-httpx.org/async/) — استخدام `httpx.AsyncClient` و`aiter_lines()` و`ASGITransport` للاختبار الحتمي.
- [Tenacity Documentation — Retrying Library](https://tenacity.readthedocs.io/en/latest/) — تطبيق التراجع الأسي مع التشويش العشوائي (`wait_exponential_jitter`) وشروط إعادة المحاولة الدقيقة.
- [MDN Web Docs — Using Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) — مواصفة بروتوكول `text/event-stream` وإطارات `event:` و`data:`.
- [Martin Fowler — Circuit Breaker Pattern](https://martinfowler.com/bliki/CircuitBreaker.html) — الشرح المعماري المرجعي لآلة حالات قاطع الدائرة ومنع الانهيارات المتتابعة.

### مرجع مرئي اختياري (تعمق إضافي خارج وقت المحطة)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN — راجع فصول التوجيه غير المتزامن والاستجابات المخصصة عند الحاجة)*.

[المحطة السابقة: مجموعات التقييم واختبارات التراجع](../03b-evaluation-datasets-and-regression/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: مساعد ذكي بمخرجات مهيكلة](../project-ai-assistant-structured-output/README.md)
