# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات بناء عميل بث `SSE` غير متزامن فوق خادم `FastAPI` يقيس `TTFT` و`ITL/TPOT` بدقة، ويعيد محاولة الأخطاء العابرة فقط عبر `tenacity`، ويُطبّق قاطع دائرة ثلاثي الحالات وإلغاءً نظيفاً في منتصف البث.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع الفحوص الآلية في [`tests/test_ux_resilience_checkpoint.py`](tests/test_ux_resilience_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **قياس `TTFT` الحقيقي** | `ttft_ms < total_latency_ms` | تسجيل زمن أول إطار `token` منفصلاً عن الزمن الكلي وحساب `mean_itl_ms` و`tpot_ms` |
| **إعادة محاولة الأخطاء العابرة** | `3 attempts -> 200 OK` | نجاح `tenacity` (`wait_exponential_jitter`) في تجاوز خطأين `429` متتاليين دون الانتقال للاحتياطي |
| **عدم إعادة الأخطاء الدائمة** | `attempts == 1` | الفشل الفوري عند `400` و`401` دون أي إعادة محاولة ودون فتح قاطع الدائرة |
| **دورة قاطع الدائرة الكاملة** | `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` | التحويل الفوري للاحتياطي عند `OPEN` (`0` مكالمات إضافية للأساسي) ثم التعافي عبر `HALF_OPEN`، أو إعادة الفتح عند فشل الاختبار |
| **الإلغاء النظيف في منتصف البث** | `cancelled=True` + `CancelledError` | إيقاف البث عند الطلب والاحتفاظ بالرموز المستلمة دون تسريب اتصالات مفتوحة |
| **أمان رسائل الخطأ** | `0 internal leaks` | إخفاء أسماء العقد (`node-eu-3`) والمفاتيح (`sk-internal`) وإرجاع رسائل عربية واضحة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة خادم `FastAPI SSE` وقياس `TTFT` الحقيقي (10 دقائق)
افحص [`examples/resilient_ai_ux.py`](examples/resilient_ai_ux.py) و[`examples/fixtures/sse_scenarios.json`](examples/fixtures/sse_scenarios.json)، وتأكد من الآتي:
1. كيف يبث المسار `/v1/stream/primary` إطارات `event: token` و`event: done` عبر `StreamingResponse(..., media_type="text/event-stream")`.
2. لماذا يسجّل `_consume_sse_once()` اللحظة `first_token_time` عند وصول الرمز الأول فقط بدلاً من انتظار انتهاء الحلقة.
3. كيف يميّز `_is_retryable_exception()` بين `TRANSIENT_HTTP_STATUSES` وبين `PERMANENT_CLIENT_STATUSES`.

### المهمة 2 — التحقق من حالات الأعطال والإلغاء (10 دقائق)
تحقق من تغطية الحالات الحرجة التالية في [`tests/test_ux_resilience_checkpoint.py`](tests/test_ux_resilience_checkpoint.py):

| الحالة | الإدخال أو حقن العطل | السلوك المتوقع |
| :--- | :--- | :--- |
| **1. ضغط مؤقت (`429`)** | تسلسل `[429, 429, 200]` | نجاح المحاولة الثالثة مع `primary_calls == 3` و`fallback_used=False` |
| **2. خطأ مصادقة (`401`) أو طلب فاسد (`400`)** | تسلسل `[401, 200]` أو `[400, 200]` | رفع `ProviderHTTPError` فوراً بعد محاولة واحدة (`primary_calls == 1`) وبقاء الدائرة `CLOSED` |
| **3. انقطاع متكرر (`503`)** | تكرار الفشل حتى `failure_threshold` | انتقال الدائرة إلى `OPEN` ثم تحويل الطلب التالي للاحتياطي دون زيادة `primary_calls` |
| **4. إلغاء منتصف البث** | إيقاف عند الرمز الثالث أو إلغاء `asyncio.Task` | حفظ الرموز المستلمة وإغلاق اتصال البث بنظافة |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. اضبط سياسة `CircuitBreaker(failure_threshold=2, cooldown_s=3.0)` مع ساعة اختبارية قابلة للتحكم.
2. اختبر سيناريو `503` متكرر يفتح الدائرة، ثم تحقّق من فشل استكشاف `HALF_OPEN` وعودة الدائرة إلى `OPEN`، ثم تعافيها إلى `CLOSED` بعد `cooldown_s` ثانية إضافية.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الفحوص بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/resilient_ai_ux.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ux_resilience_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى

- [ ] تشغيل [`examples/resilient_ai_ux.py`](examples/resilient_ai_ux.py) وملاحظة الفارق الفعلي بين `TTFT` و`Total Latency`.
- [ ] اجتياز جميع اختبارات [`tests/test_ux_resilience_checkpoint.py`](tests/test_ux_resilience_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] التحقق من أن أخطاء `400/401` لا تُعاد محاولتها أبداً وأن الرسائل المعروضة للمستخدم خالية من أي تفاصيل داخلية.

[العودة إلى صفحة المحطة](README.md)
