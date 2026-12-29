[المحطة السابقة: ميزانيات التكلفة وزمن الاستجابة](../../level-3-advanced/15-cost-and-latency-budgets/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الصلاحيات والعزل الأمني (`Sandboxing`)](../17-permissions-and-sandboxing/README.md)

# المحطة 16 — التنسيق الإنتاجي الموثوق (`Reliable Production Orchestration`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/16-reliable-production-orchestration/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` أنماط الاعتمادية وتصنيف أخطاء `HTTP` ومعادلات التحمل + `45 د` بناء `ReliableAgentOrchestrator` عبر `httpx` و`respx` و`tenacity` و`asyncio.timeout` و`Semaphore` + `30 د` تحليل عزل الحواجز `Bulkhead` ومفاتيح `SHA-256` وآلة قاطع الدائرة + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [ميزانيات التكلفة وزمن الاستجابة (`15`)](../../level-3-advanced/15-cost-and-latency-budgets/README.md) · [أمن خوادم `MCP` وتفويض `OAuth 2.1` وسلسلة التوريد (`14b`)](../../level-3-advanced/14b-mcp-security-oauth-and-supply-chain/README.md) |
| **الحزم الفعلية** | `httpx>=0.27`، `respx>=0.21`، `pydantic>=2.9`، `tenacity>=8.2`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) · [`assignment.md`](assignment.md) · [`tests/test_reliable_orchestration_checkpoint.py`](tests/test_reliable_orchestration_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الوكلاء الإنتاجية لا تنهار الخدمة غالباً بسبب عطل لحظي واحد في واجهة برمجية خارجية، بل بسبب **تضخيم العطل ذاتياً (`Self-Inflicted Retry Storm`)** و**تآكل التزامن (`Cascading Thread/Coroutine Starvation`)**. عندما تتباطأ خدمة الفوترة (`billing`) أو تعيد واجهة نموذج `HTTP 429` أو `503`، فإن حلقة إعادة محاولة بدائية تسبّب أربعة إخفاقات متتابعة:

1. **إعادة محاولة الأخطاء الطرفية (`400` و`401` و`403` و`404` و`422`):** تكرار طلب خاطئ الصياغة أو منتهي الصلاحية يهدر الحصة الزمنية ويُلوّث عدّادات قاطع الدائرة بأخطاء عميل لا علاقة لها بصحة الخادم.
2. **تزامن المحاولات (`Thundering Herd`) وتجاهل `Retry-After`:** انتظار زمن ثابت دون **التأخير العشوائي الكامل (`Full Jitter`)** يجعل مئات الوكلاء يضربون الخادم المتعافي في اللحظة نفسها، كما أن تجاهل ترويسة `Retry-After` في ردود `429` يُطيل الحظر.
3. **غياب عزل الحواجز (`Bulkhead Isolation`) والموعد النهائي لكل محاولة:** بضعة طلبات عالقة نحو خدمة بطيئة (`billing`) دون `asyncio.timeout` ودون حاجز `asyncio.Semaphore` مستقل تستولي على كل شقوق التزامن وتُجمّد الخدمات السليمة مثل `search`.
4. **تنفيذ الآثار الجانبية مرتين عند إعادة المحاولة:** نجاح الطلب على الخادم مع انقطاع الاستجابة قبل وصولها للوكيل يؤدي إلى خصم مالي أو إنشاء تذكرة مكررة ما لم يُربط الطلب بمفتاح عدم تكرار حتمي (`SHA-256 Idempotency-Key`).

الحل الإنتاجي المعتمد في [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) يوحّد خمس طبقات اعتمادية فعلية فوق `httpx.AsyncClient` و`tenacity.AsyncRetrying` و`pydantic` v2:

1. **ذاكرة عدم التكرار ببصمة `SHA-256` (`IdempotencyStore`):** حساب بصمة قانونية حتمية عبر `(dependency, method, url, payload)` وإرسالها في ترويسة `Idempotency-Key`، مع إعادة النتيجة المخزّنة فوراً عند التطابق (`cached=True` و`attempts=0`) ورفض إعادة استخدام المفتاح الصريح بحمولة مختلفة برمز `IDEMPOTENCY_CONFLICT`.
2. **آلة حالات قاطع الدائرة بساعة رتيبة قابلة للحقن (`CircuitBreaker`):** انتقال دقيق `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` عبر `clock: Callable[[], float] = time.monotonic` دون أي انتظار حقيقي في الاختبارات، مع حدّ أقصى لمسابير `HALF_OPEN` وإعادة فتح فورية بطابع زمني جديد عند فشل المسبار.
3. **حواجز تزامن مستقلة لكل خدمة (`DependencyBulkhead` عبر `asyncio.Semaphore`):** تخصيص سقف مستقل لكل اعتماد خارجي (`dependency_limits={"billing": 2, "search": 4}`) لرفض الطلب الفائض فورياً برمز `BULKHEAD_SATURATED` بينما تواصل الخدمات السليمة العمل بلا توقف.
4. **موعد نهائي لكل محاولة عبر `asyncio.timeout` وتصنيف دقيق لحالات `HTTP`:** التعامل مع `502` و`503` و`504` و`TimeoutError` كأخطاء عابرة قابلة لإعادة المحاولة بآلية **التأخير العشوائي الكامل (`Full Jitter`)** عبر `tenacity.AsyncRetrying` وخطاف انتظار غير متزامن قابل للحقن، واحترام ترويسة `Retry-After` لردود `429` بسقف أقصى، مقابل إيقاف فوري لأخطاء `400` و`401` و`403` و`404` و`422` من المحاولة الأولى دون فتح قاطع الدائرة.
5. **توافق `run_coro()` وحجب الأسرار الآمن للسداسي عشري:** تشغيل آمن داخل حلقات أحداث `Colab`/`Jupyter`، وحجب مفاتيح `API` وبيانات الهوية والجوال والآيبان من رسائل الأخطاء دون إتلاف معرّفات `trace_id` أو بصمات `SHA-256`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد الاعتمادية | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إعادة المحاولة والانتظار** | `tenacity.AsyncRetrying` مع **التأخير العشوائي الكامل (`Full Jitter`)** وسقف `3` محاولات واحترام `Retry-After` لردود `429` | انتظار متساوٍ (`Equal Jitter`) عند وجود حدّ أدنى إلزامي للكمون بين المحاولات | إعادة المحاولة دون سقف أو بفترات ثابتة أو إعادة محاولة `400`/`401`/`403`/`404`/`422` |
| **عزل الاعتماديات (`Bulkhead`)** | `asyncio.Semaphore` مستقل لكل خدمة خارجية مع رفض سريع (`BULKHEAD_SATURATED`) ومراقبة `peak_active` و`rejected` | طوابير رسائل غير متزامنة (`Queue` + `Dead-Letter Queue`) للمهام الخلفية غير المتزامنة | مشاركة مجمع اتصالات واحد بلا سقف بين خدمة فوترة بطيئة وخدمة بحث حرجة |
| **قاطع الدائرة (`Circuit Breaker`)** | آلة حالات `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` بساعة رتيبة لكل خدمة منفصلة، لا تُحتسب فيها أخطاء `4xx` الطرفية | قاطع دائرة تكيّفي بنسبة الخطأ (`Sliding Window Failure Rate`) لحركة المرور الكثيفة | قاطع دائرة عام واحد لكل الخدمات، أو فتح الدائرة بسبب خطأ تحقق `422` من المستخدم |
| **عدم التكرار (`Idempotency`)** | بصمة `SHA-256` للحمولة القانونية مع ترويسة `Idempotency-Key` ورفض تعارض الحمولة (`IDEMPOTENCY_CONFLICT`) | تخزين المفاتيح في `Redis` أو `PostgreSQL` مع مهلة `24h` للأنظمة الموزعة متعددة النسخ | إعادة إرسال عمليات `POST` المالية أو الإنشاء دون مفتاح عدم تكرار |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُفعّل إعادة المحاولة التلقائية على عمليات غير متكافئة التكرار (`Non-Idempotent Mutations`) لا يدعم الخادم المستقبِل فيها ترويسة `Idempotency-Key` ولا يمكنك التحقق من أثرها مسبقاً (مثل بوابة دفع قديمة أو أمر طباعة مباشر)؛ في تلك الحالة أوقف إعادة المحاولة عند أول انقطاع، وسجّل العملية بحالة معلّقة (`UNCERTAIN_COMMIT`) للمطابقة اليدوية أو عبر آلية تسوية خلفية (`Reconciliation`).

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    REQ["OrchestratorRequest<br/>(dependency / method / url / payload)"] --> IDEM{"1. SHA-256 Idempotency Store"}
    IDEM -- "Exact Match" --> HIT["Return Cached Result<br/>(cached=True · attempts=0)"]
    IDEM -- "Key + Different Payload" --> CONF["Reject: IDEMPOTENCY_CONFLICT"]
    IDEM -- "Miss" --> CB{"2. Circuit Breaker FSM<br/>CLOSED / OPEN / HALF_OPEN"}
    CB -- "OPEN & Cooldown Active" --> FASTOPEN["Fail Fast: CIRCUIT_OPEN"]
    CB -- "Allowed / HALF_OPEN Probe" --> BH{"3. Dependency Bulkhead<br/>asyncio.Semaphore(limit)"}
    BH -- "Pool Saturated" --> BHSAT["Fail Fast: BULKHEAD_SATURATED"]
    BH -- "Slot Acquired" --> TRY["4. tenacity.AsyncRetrying<br/>+ asyncio.timeout(timeout_s)"]
    TRY --> CLS{"5. Classify HTTP / Error"}
    CLS -- "2xx" --> OK["record_success() -> CLOSED<br/>Cache SHA-256 -> Return OK"]
    CLS -- "400/401/403/404/422" --> TERM["Terminal Fail-Fast (1 attempt)<br/>Breaker stays CLOSED"]
    CLS -- "429 Retry-After" --> RA["Wait capped Retry-After<br/>record_failure() -> Retry"]
    CLS -- "502/503/504/Timeout" --> FJ["Wait Full Jitter Backoff<br/>record_failure() -> Retry if not OPEN"]
```

### المعادلات الهندسية للاعتمادية والعزل

1. **معادلة التأخير العشوائي الكامل (`Full Jitter Exponential Backoff`):**
   في المحاولة رقم $k \ge 1$ مع تأخير أساس $T_{\text{base}}$ وسقف أقصى $T_{\text{max}}$، يُسحب زمن الانتظار عشوائياً بالتوزيع المنتظم لكسر التزامن بين الوكلاء:

$$t_k \sim \mathcal{U}\!\left(0,\; \min\!\left(T_{\max},\; T_{\text{base}} \cdot 2^{k-1}\right)\right)$$

   أما في حالة `HTTP 429` المزوّدة بترويسة `Retry-After` رقمية $r$، فيُطبّق الانتظار المحكوم بالسقف الأعلى:

$$t_{429} = \min\!\left(\max(0,\; r),\; T_{\text{retry-after-max}}\right)$$

2. **قانون ليتل لحجم حاجز التزامن (`Bulkhead Sizing via Little's Law`):**
   لكل اعتماد خارجي بمعدل وصول $\lambda_{\text{dep}}$ ومتوسط زمن استجابة $W_{\text{dep}}$، يُحدّد سقف الحاجز $C_{\text{dep}}$ لاحتواء الانفجار الزمني ومنع استنزاف بقية الخدمات:

$$L_{\text{dep}} = \lambda_{\text{dep}} \cdot W_{\text{dep}} \le C_{\text{dep}}$$

   عند ارتفاع $W_{\text{dep}}$ فجأةً في `billing` (مثلاً من `0.1s` إلى `5s`)، يُوقف السقف $C_{\text{billing}} = 2$ التضخم فوراً ويعزل الأثر عن `search`.

3. **الإتاحة الفعلية تحت قاطع الدائرة (`Circuit Breaker Effective Availability`):**
   يقلّص قاطع الدائرة زمن الانتظار المهدر أثناء الانقطاع عبر الفشل الفوري خلال مهلة الاسترداد $T_{\text{recovery}}$ قبل السماح بمسبار `HALF_OPEN` واحد:

$$A_{\text{eff}} = \frac{T_{\text{healthy}}}{T_{\text{healthy}} + T_{\text{detect}} + T_{\text{recovery}}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في القياسات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عاصفة إعادة المحاولة (`Retry Storm`)** | تضاعف الحمل `5x` عند بدء تعافي الخادم | إعادة المحاولة بزمن ثابت دون **التأخير العشوائي الكامل (`Full Jitter`)** أو عدم التوقف عند فتح الدائرة | تفعيل `FullJitterWithRetryAfterWait` في `tenacity.AsyncRetrying` وإيقاف الحلقة فور تحوّل الدائرة إلى `OPEN` |
| **2. فتح قاطع الدائرة بسبب أخطاء `4xx`** | حجب جميع المستخدمين رغم أن الخادم سليم تماماً | عدّ استجابات `400` أو `401` أو `422` ضمن إخفاقات قاطع الدائرة | تصنيف `400`/`401`/`403`/`404`/`422` كخطأ طرفي (`TerminalClientError`) ينتهي في محاولة واحدة دون استدعاء `record_failure()` |
| **3. تجويع الخدمات السليمة بسبب خدمة بطيئة** | تعطل `search` السريعة بالتزامن مع تباطؤ `billing` | غياب عزل الحواجز (`Bulkhead`) وغياب `asyncio.timeout` لكل استدعاء | تخصيص `DependencyBulkhead` مستقل لكل خدمة (`asyncio.Semaphore`) ولفّ كل طلب بكتلة `asyncio.timeout(timeout_s)` |
| **4. ازدواجية العمليات المالية أو التذاكر** | إنشاء تذكرتين متطابقتين بعد انقطاع شبكة مؤقت | إعادة إرسال `POST` دون بصمة `SHA-256` موحّدة وترويسة `Idempotency-Key` | استخدام `compute_idempotency_digest()` و`IdempotencyStore` مع فحص تعارض الحمولة (`IDEMPOTENCY_CONFLICT`) |
| **5. تسرب أسرار في سجلات أخطاء `HTTP`** | ظهور `sk-proj-...` أو رقم هوية في نص استجابة الخطأ المسجّل | حفظ `response.text` الخام مباشرة في حقل `error` | تمرير نصوص الأخطاء عبر `redact_orchestrator_error()` بحدود آمنة تحفظ `trace_id` وبصمات `SHA-256` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) عرضاً متكاملاً عبر `respx.mock` و`httpx.AsyncClient` يثبت التعافي من `503`، واحترام `429 Retry-After`، والفشل الفوري لأخطاء `400` مع حجب الأسرار، وإصابة ذاكرة `SHA-256`، وعزل حاجز `billing` عن `search`، وانتقالات قاطع الدائرة `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` بساعة افتراضية دون أي انتظار حقيقي.

```bash
# تشغيل المنسّق الإنتاجي الموثوق والتحقق من جميع المسارات
PYTHONDONTWRITEBYTECODE=1 python3 examples/reliable_orchestrator.py

# تشغيل بوابة اختبارات إثبات البناء (19 اختباراً حتمياً في أقل من ثانية)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_reliable_orchestration_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **أنماط الاعتمادية وتصنيف أخطاء `HTTP` ومعادلات التحمل (30 دقيقة):** استيعاب الفرق بين الأخطاء العابرة والطرفية، ومعادلة التأخير العشوائي الكامل وقانون ليتل للحواجز.
2. **بناء وتشغيل `ReliableAgentOrchestrator` في `Colab` (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص التكامل الفعلي بين `httpx.AsyncClient` و`respx` و`tenacity.AsyncRetrying` و`asyncio.timeout`.
3. **تجارب عزل `Bulkhead` ومفاتيح `SHA-256` وآلة قاطع الدائرة (30 دقيقة):** اختبار إشباع `billing` دون تعطيل `search`، ورصد تعارض مفتاح عدم التكرار، واختبار إعادة فتح الدائرة عند فشل مسبار `HALF_OPEN`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع اختبارات `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Martin Fowler — CircuitBreaker Pattern](https://martinfowler.com/bliki/CircuitBreaker.html) — الشرح المرجعي الكلاسيكي لآلة حالات قاطع الدائرة (`CLOSED` و`OPEN` و`HALF_OPEN`).
- [AWS Builders' Library — Timeouts, Retries, and Backoff with Jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) — المرجع الهندسي الأساسي لتصميم المهل الزمنية وإعادة المحاولة بالتأخير العشوائي الكامل (`Full Jitter`).
- [AWS Builders' Library — Using Load Shedding to Avoid Overload](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) — حماية الخدمات عبر الحواجز وتفريغ الحمل المبكر عند التشبع.
- [Tenacity Documentation — Retrying Library for Python](https://tenacity.readthedocs.io/en/latest/) — توثيق `AsyncRetrying` وشروط الإيقاف وسياسات الانتظار المخصصة في بايثون.
- [HTTPX — Async Support Guide](https://www.python-httpx.org/async/) — استخدام `httpx.AsyncClient` وتدفقات الشبكة غير المتزامنة الإنتاجية.
- [RESPX — Mock HTTPX Library](https://lundberg.github.io/respx/) — محاكاة استجابات `HTTP` وأعطال `429`/`503` حتمياً في الاختبارات دون شبكة خارجية.
- [Hugging Face — AI Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) — مبادئ بناء وتنسيق أنظمة الوكلاء الموثوقة في بيئات التشغيل.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — تحويل تنسيق الوكلاء إلى بنية إنتاجية موثوقة ومنضبطة الحالة.
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — أمن وتكامل طبقة أدوات الوكلاء وحماية استدعاءاتها في الإنتاج.

[المحطة السابقة: ميزانيات التكلفة وزمن الاستجابة](../../level-3-advanced/15-cost-and-latency-budgets/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الصلاحيات والعزل الأمني (`Sandboxing`)](../17-permissions-and-sandboxing/README.md)
