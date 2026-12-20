[مشروع المستوى المتقدم: خدمة RAG متعددة الوسائط](../../level-3-advanced/project-multimodal-rag-eval-suite/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل والتسليم المستمر والحاويات](../16-cicd-and-containers/README.md)

# المعمارية وقابلية التوسع (`Architecture & Scalability`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/15-architecture-and-scalability/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` معمارية حدود RPM/TPM والضغط العكسي + `45 د` بناء وتجربة خدمة FastAPI في Colab + `30 د` التحويل التلقائي بين المزوّدين وعامل الفهرسة الخلفي + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | مشروع المستوى المتقدم: خدمة RAG متعددة الوسائط (`project-multimodal-rag-eval-suite`) |
| **الحزم الفعلية** | `fastapi`، `pydantic`، `httpx`، `respx`، `tiktoken`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/scalability_simulator.py`](examples/scalability_simulator.py) · [`examples/fixtures/recorded_failover_cassette.json`](examples/fixtures/recorded_failover_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_scalability_checkpoint.py`](tests/test_scalability_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تختلف خدمات الذكاء الاصطناعي التوليدي جذرياً عن خدمات الويب التقليدية: فالطلب الواحد قد يحجز اتصالاً طويلاً يستهلك آلاف الرموز (`Tokens`) وليس مجرد مللي ثانية على قاعدة بيانات. وعندما يتضاعف الحمل فجأة أو يتعرض مزوّد النموذج الأساسي لاختناق (`HTTP 429` أو `503`) أو يُرسل مستأجر واحد (`Noisy Neighbor`) مطالبات ضخمة، تنهار الخدمة غير المحمية بالكامل وتنفد ذاكرتها وتغرق بطلبات منتهية المهلة.

تبني هذه المحطة **بوابة FastAPI ASGI حقيقية** لقابلية التوسع والمرونة عبر أربع ركائز إنتاجية:
1. **وسيط حدّ مزدوج للطلبات والرموز لكل مستأجر (`Dual RPM + TPM Tenant Rate-Limiting Middleware`):** يستخدم خوارزمية الخزان المتدرّج (`TokenBucket`) على بُعدين متزامنين (`RPM` للطلبات و`TPM` للرموز) مع حساب دقيق لرموز المطالبة والحد الأقصى للمخرجات عبر **`tiktoken` (`o200k_base`)**، ويعيد `HTTP 429` مع ترويسات `Retry-After` و`X-RateLimit-Remaining-Requests` و`X-RateLimit-Remaining-Tokens` دون خصم أي رصيد عند الرفض الذري.
2. **التوازي المقيّد وإسقاط الحمل الفائض (`Bounded Concurrency & Load Shedding`):** يفرض سقفاً صارماً على الطلبات المتزامنة عبر `asyncio.Semaphore` وحدّ انتظار مقيّد (`max_waiting`)، فيسقط الطلبات الفائضة فوراً برمز `HTTP 503` وترويسة `Retry-After` لحماية زمن استجابة الطلبات المقبولة.
3. **التحويل التلقائي بين المزوّدين (`Primary-to-Fallback Provider Failover`):** يستخدم `httpx.AsyncClient` للتحويل السلس من المزوّد الأساسي إلى المزوّد الاحتياطي عند الأعطال المؤقتة (`503` أو `429`)، مع **الفشل الفوري (`Fail-Fast`)** عند أخطاء المصادقة (`401`) حتى لا تُهدر محاولات إضافية على مفاتيح غير صالحة.
4. **عامل الفهرسة الخلفي غير المتزامن (`Async Background Ingestion Worker`):** يفصل المسار التفاعلي (`/v1/generate`) عن مسار فهرسة المستندات الثقيلة (`/v1/ingest`) عبر طابور مقيّد السعة (`asyncio.Queue`) يُدار داخل دورة حياة FastAPI (`lifespan`)، فيرد فوراً برمز `202 Accepted` (أو `503` عند امتلاء الطابور) ويتيح متابعة حالة المعالجة والتجزئة وحساب الرموز عبر `/v1/jobs/{job_id}`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تحديد معدل المستأجرين (`RPM + TPM`)** | **`Redis` (`Lua` أو `GCRA`) موزعاً لكل `tenant_id`** مع حساب `tiktoken` مسبق | خزان مزدوج داخل الذاكرة (`In-Process TokenBucket`) عند تشغيل نسخة واحدة أو في اختبارات `ASGI` | الاكتفاء بحدّ `RPM` فقط وإهمال `TPM` مما يسمح لطلب واحد ضخم باستنزاف حصة المزوّد |
| **التحكم بالتوازي والضغط العكسي** | **`asyncio.Semaphore` + سقف انتظار مقيّد** + `HTTP 503` و`Retry-After` | بوابة خارجية (`Envoy` / `Nginx` `max_connections`) أمام عدة نسخ `Uvicorn` | استخدام طابور غير محدود السعة (`Queue(maxsize=0)`) يؤدي لتراكم الذاكرة وانتهاء مهل جميع العملاء |
| **التحويل بين المزوّدين (`Failover`)** | **بوابة `httpx` غير متزامنة أو `LiteLLM` / `Portkey`** بتحويل انتقائي لرموز `429`/`503` فقط | قاطع دائرة (`Circuit Breaker`) يوجّه الحركة مؤقتاً للمزوّد الاحتياطي عند ارتفاع أخطاء الأساسي | إعادة المحاولة أو التحويل عند `400` أو `401` لأنها أخطاء غير قابلة للتعافي وتضاعف الكمون |
| **المهام الثقيلة (`Ingestion`)** | **طابور مستقل (`Redis Streams` / `Celery` / `ARQ`)** + نقطة `202 Accepted` وحالة `/v1/jobs/{id}` | طابور `asyncio.Queue` داخل `FastAPI lifespan` للخدمات المتوسطة أو النماذج الأولية المقيّدة | تنفيذ تقطيع وفهرسة ملفات `PDF` داخل معالج طلب الدردشة المتزامن نفسه |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ نظام طوابير خلفية موزّعة ولا بوابة تحويل متعددة المزوّدين لأداة داخلية صغيرة تخدم أقل من `10` مستخدمين بمعدل طلبات منخفض جداً (`< 2 RPM`) وبحمل نصي قصير؛ فإدارة الطوابير وحالات المهام ومفاتيح عدة مزوّدين تضيف تعقيداً تشغيلياً غير مبرر في المراحل المبكرة. ابدأ بحدّ توازي بسيط (`Semaphore`) ومهلة اتصال صارمة، ثم فعّل حدود `RPM/TPM` الموزّعة والطوابير المنفصلة عند ظهور تعدّد المستأجرين أو أحمال الفهرسة الثقيلة.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    REQ["Client Request<br/>X-Tenant-Id"] --> MW["DualRateLimitMiddleware<br/>RPM + TPM (tiktoken)"]
    MW -- "RPM or TPM Exhausted" --> R429["HTTP 429<br/>Retry-After + X-RateLimit-*"]
    MW -- "Allowed" --> GATE{"BoundedConcurrencyGate<br/>Semaphore + max_waiting"}
    GATE -- "Saturated" --> R503["HTTP 503<br/>Retry-After (Load Shed)"]
    GATE -- "Slot Acquired" --> PRIM["Primary LLM (httpx)"]
    PRIM -- "200 OK" --> OUT["200 JSON Response"]
    PRIM -- "429 / 503" --> SEC["Fallback Provider"]
    SEC --> OUT
    PRIM -- "401 Auth Error" --> R401["HTTP 401 Fail-Fast<br/>(Skip Fallback)"]
    ING["POST /v1/ingest"] --> Q{"Bounded asyncio.Queue<br/>(FastAPI lifespan)"}
    Q -- "Full" --> Q503["HTTP 503 Queue Full"]
    Q -- "Enqueued" --> R202["202 Accepted -> Worker -> GET /v1/jobs/{id}"]
```

### 1. معادلة إعادة التعبئة لخزان `RPM/TPM` وحساب `Retry-After`

لكل مستأجر $u$ وبُعد حصة $d \in \{\text{RPM}, \text{TPM}\}$ بسعة قصوى $C_d$ ومعدل تعبئة $r_d$ (وحدة/ثانية)، يتحدّث الرصيد المتاح عند اللحظة $t$ انطلاقاً من آخر تحديث $t_0$ وفق:

$$B_d(t) = \min\!\left(C_d,\; B_d(t_0) + (t - t_0)\cdot r_d\right)$$

ويُقبل الطلب ذو التكلفة التقديرية $c_{\text{tok}} = T_{\text{prompt}} + T_{\text{max\_out}}$ فقط إذا تحقّق الشرطان معاً ذرياً ($B_{\text{RPM}}(t) \ge 1$ و$B_{\text{TPM}}(t) \ge c_{\text{tok}}$). وعند الرفض يُحسب زمن الانتظار الأدنى:

$$\text{Retry-After}_d = \left\lceil \frac{\max(0,\; c_d - B_d(t))}{r_d} \right\rceil$$

### 2. قانون ليتل (`Little's Law`) لتحديد سقف التوازي المقيّد

للحفاظ على استقرار الكمون عند معدل وصول $\lambda$ (طلب/ثانية) ومتوسط زمن معالجة $W$ (ثانية)، فإن متوسط عدد الطلبات الجارية بالتوازي هو:

$$L = \lambda \cdot W$$

لذلك يجب ضبط `max_concurrent` قريباً من سعة الخادم ومزوّد النموذج ($L_{\max}$)، وإسقاط الفائض برمز `503` بدلاً من السماح بتضخم زمن الانتظار $W$ بلا حدود.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. استنزاف حصة المزوّد رغم تطبيق `RPM`** | ظهور `429` من مزوّد النموذج بينما كل مستأجر تحت حد الطلبات | فرض حدّ `RPM` فقط وإغفال حدّ `TPM` للمطالبات الطويلة | تطبيق وسيط مزدوج `RPM + TPM` يقدّر الرموز عبر `tiktoken` قبل قبول الطلب |
| **2. تسرب رصيد `RPM` عند رفض `TPM`** | نفاد حصة الطلبات لمستأجر رغم رفض طلباته الضخمة برمز `429` | خصم `RPM` أولاً ثم فحص `TPM` ورفض الطلب دون التراجع | فحص كلا الخزانين ذرياً (`can_consume`) قبل خصم أي رصيد |
| **3. تضاعف زمن الفشل عند انتهاء صلاحية المفتاح** | مضاعفة الكمون وتسجيل فشلين متتاليين لكل طلب مع خطأ مصادقة | تحويل أخطاء `401` إلى المزوّد الاحتياطي بدلاً من الفشل الفوري | حصر التحويل التلقائي في `429`/`503` وإرجاع `401` فوراً (`Fail-Fast`) |
| **4. نفاد الذاكرة (`OOM`) أثناء موجة رفع مستندات** | ارتفاع استهلاك الذاكرة تدريجياً حتى إعادة تشغيل الحاوية | استخدام `asyncio.Queue(maxsize=0)` غير المقيّد في مسار الفهرسة | فرض `maxsize` صارم على الطابور وإرجاع `503` مع `Retry-After` عند امتلائه |
| **5. بقاء مهام معلّقة عند إعادة نشر الخدمة** | فقدان مهام قيد المعالجة أو تحذيرات `Task was destroyed` عند الإيقاف | إنشاء مهام خلفية عشوائية خارج دورة حياة `FastAPI lifespan` | إدارة طابور وعامل المعالجة داخل `lifespan` وإغلاقه بإشارة إنهاء نظيفة |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/scalability_simulator.py`](examples/scalability_simulator.py) بنمطين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `google.colab.userdata` أولاً ثم متغيرات البيئة، ويرسل طلبات `httpx.AsyncClient` حقيقية عبر بوابة `FastAPI` نفسها.
- **الوضع المسجّل للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يعترض نداءات المزوّد الأساسي والاحتياطي عبر `respx.MockRouter` باستخدام [`examples/fixtures/recorded_failover_cassette.json`](examples/fixtures/recorded_failover_cassette.json) فوق تطبيق `FastAPI` ASGI حقيقي وبصفر `time.sleep` أو `asyncio.sleep`.

```bash
# تشغيل مختبر التوسع والمرونة عبر FastAPI ASGI
PYTHONDONTWRITEBYTECODE=1 python3 examples/scalability_simulator.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_scalability_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية حدود `RPM/TPM` والضغط العكسي (25 دقيقة):** استيعاب الخزان المزدوج وقانون ليتل وسياسة إسقاط الحمل الفائض.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) واختبار `429` و`503` عبر `httpx.ASGITransport`.
3. **التحويل بين المزوّدين وعامل الفهرسة الخلفي (30 دقيقة):** التحقق من التحويل عند `503`/`429` والفشل الفوري عند `401` وإدارة دورة حياة `lifespan`.
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز جميع اختبارات `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعيارية أساسية
- [AWS Builders' Library — Using Load Shedding to Avoid Overload](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) — المرجع الهندسي الأساسي لحماية الأنظمة عبر إسقاط الحمل الفائض وإدارة الطوابير المقيّدة.
- [OpenAI API — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — إرشادات التوسع وحدود `RPM`/`TPM` وإدارة الكمون في خدمات النماذج اللغوية.
- [FastAPI Official Docs — Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) — إدارة الموارد والعمال الخلفيين النظيفة عند بدء وإيقاف تطبيق FastAPI.
- [HTTPX Official Docs — Async Support](https://www.python-httpx.org/async/) — بناء عملاء HTTP غير متزامنين وتمرير اختبارات `ASGITransport`.
- [RESPX Official Docs — Mock HTTPX](https://lundberg.github.io/respx/) — محاكاة استجابات المزوّدين وأعطال الشبكة حتمياً فوق `httpx`.
- [OpenAI tiktoken Repository](https://github.com/openai/tiktoken) — المكتبة القياسية لحساب عدد الرموز بدقة قبل تمرير الطلب للمزوّد.

### شروحات مرئية مختارة (YouTube)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *بناء خدمات FastAPI الإنتاجية وهيكلة المسارات والوسطاء.*
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *توسيع وتشغيل الخدمات السحابية المعبّأة في حاويات عند ارتفاع الحمل.*

[مشروع المستوى المتقدم: خدمة RAG متعددة الوسائط](../../level-3-advanced/project-multimodal-rag-eval-suite/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل والتسليم المستمر والحاويات](../16-cicd-and-containers/README.md)
