# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التنسيق الإنتاجي الموثوق (`Reliable Production Orchestration`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء منسّق الاعتمادية الإنتاجي `ReliableAgentOrchestrator` فوق `httpx.AsyncClient` و`respx` و`pydantic` v2 و`tenacity.AsyncRetrying`: آلة قاطع الدائرة (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) بساعة رتيبة قابلة للحقن، ومهلة `asyncio.timeout` لكل محاولة، وحواجز التزامن المستقلة (`DependencyBulkhead`)، وذاكرة عدم التكرار ببصمة `SHA-256` مع كشف التعارض، والتصنيف الدقيق لحالات `429`/`502`/`503`/`504` مقابل الإيقاف الفوري لأخطاء `4xx` الطرفية.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_reliable_orchestration_checkpoint.py`](tests/test_reliable_orchestration_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **آلة حالات قاطع الدائرة (`FSM`)** | `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` | انتقالات حتمية عبر `FakeClock` مع إعادة فتح فورية بطابع زمني جديد عند فشل مسبار `HALF_OPEN` |
| **مهلة `asyncio.timeout` لكل محاولة** | استرداد أو `TIMEOUT_EXHAUSTED` | تصنيف `TimeoutError` كخطأ عابر قابل لإعادة المحاولة دون تجميد الحلقة |
| **عزل الحواجز (`DependencyBulkhead`)** | `BULKHEAD_SATURATED` + نجاح السليم | إشباع خدمة `billing` عند السقف `2` مع استمرار خدمة `search` بالعمل دون أي حجب |
| **ذاكرة عدم التكرار (`SHA-256`)** | `cached=True` و`IDEMPOTENCY_CONFLICT` | إعادة النتيجة المخزّنة بصفر استدعاءات إضافية، ورفض إعادة استخدام المفتاح الصريح بحمولة مختلفة |
| **تصنيف أخطاء `HTTP` عبر `respx`** | `429`/`5xx` يُعاد و`4xx` يفشل فوراً | احترام ترويسة `Retry-After` بسقف أقصى، والتأخير العشوائي الكامل (`Full Jitter`) لردود `502`/`503`/`504`، وإيقاف `400`/`401`/`403`/`404`/`422` من المحاولة `1` دون فتح الدائرة |
| **الحجب الآمن ومخطط `strict: true`** | سلامة `trace_id` و`SHA-256` | حجب `sk-proj-` و`sk-ant-` و`ghp_` و`hf_` والهوية والجوال والآيبان مع بقاء السلاسل السداسية سليمة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة آلة قاطع الدائرة وتصنيف أخطاء `HTTP` (10 دقائق)
افحص `CircuitBreaker` و`FullJitterWithRetryAfterWait` و`ReliableAgentOrchestrator._send_once` في [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) وتأكد من:
1. أن أخطاء `400` و`401` و`403` و`404` و`422` ترفع `TerminalClientError` فلا يُعاد تشغيلها في `tenacity` ولا تُستدعى معها `breaker.record_failure()`.
2. أن `429` تقرأ `Retry-After` الرقمية وتُمرّرها إلى خطاف الانتظار القابل للحقن بعد تقييدها بسقف `max_retry_after_s`.

### المهمة 2 — تشغيل عرض `respx` والتحقق من عزل الحواجز وعدم التكرار (8 دقائق)
شغّل [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) وتحقق من:
1. استرداد طلب `503 -> 503 -> 200` في `3` محاولات مع تسجيل تأخيرين من **التأخير العشوائي الكامل (`Full Jitter`)**.
2. رفض الطلب الثالث المتزامن على `billing` برمز `BULKHEAD_SATURATED` بينما ينجح طلب `search` فوراً.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`resilience_chaos_challenge`):
1. أنشئ منسّقاً باستخدام `FakeClock` و`CircuitBreakerConfig(failure_threshold=2, recovery_timeout_s=20.0)` و`dependency_limits={"payments": 1, "catalog": 3}`.
2. حاكِ عبر `respx.mock` استجابة `503` ثم `503` ثم `200` على مسار `https://payments.sdc.sa/v1/capture`، وتحقق من تحول الدائرة إلى `OPEN` ثم تقدّم بالساعة `+20.0` ثانية وأثبت نجاح مسبار `HALF_OPEN` وعودة الدائرة إلى `CLOSED`.
3. اختبر إعادة استخدام المفتاح الصريح نفسه بحمولة مختلفة وأثبت إرجاع `IDEMPOTENCY_CONFLICT`، وأعد قاموساً منظماً يتضمن `breaker_after_outage` و`recovered_status` و`conflict_status` و`retry_delays_count`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/reliable_orchestrator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_reliable_orchestration_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 17

- [ ] استيعاب دورة `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` بساعة رتيبة قابلة للحقن.
- [ ] التمييز الحتمي بين أخطاء `429`/`502`/`503`/`504` القابلة لإعادة المحاولة وأخطاء `4xx` الطرفية.
- [ ] التحقق من عزل الحواجز (`DependencyBulkhead`) ومنع الآثار المكررة ببصمة `SHA-256`.
- [ ] اجتياز جميع اختبارات [`tests/test_reliable_orchestration_checkpoint.py`](tests/test_reliable_orchestration_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
