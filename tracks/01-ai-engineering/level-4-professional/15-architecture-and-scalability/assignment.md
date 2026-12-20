# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المعمارية وقابلية التوسع

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء بوابة `FastAPI ASGI` قابلة للتوسع تضم وسيط حدّ مزدوج `RPM + TPM` يعتمد على `tiktoken`، وبوابة توازي مقيّد تسقط الحمل الفائض برمز `503`، وعميل تحويل تلقائي بين المزوّدين (`httpx` + `respx`) يفشل فوراً عند `401`، وعامل فهرسة خلفي مقيّد السعة داخل `FastAPI lifespan`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_scalability_checkpoint.py`](tests/test_scalability_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حدّ `RPM + TPM` المزدوج عبر `tiktoken`** | `HTTP 429` + ترويسات كاملة | التحقق من `Retry-After` و`X-RateLimit-Remaining-Requests` و`X-RateLimit-Remaining-Tokens` وعدم خصم `RPM` عند رفض `TPM` |
| **عزل المستأجرين (`Tenant Isolation`)** | صفر تأثير متبادل | استنزاف حصة `tenant-a` لا يمنع قبول طلبات `tenant-b` بنجاح `200 OK` |
| **التوازي المقيّد وإسقاط الحمل الفائض** | `HTTP 503` + `Retry-After` | إشغال الخانات النشطة عبر `asyncio.Event` وإسقاط الطلب الفائض فوراً دون أي `asyncio.sleep` |
| **التحويل بين المزوّدين (`Failover`)** | تحويل لرموز `503`/`429` وفشل فوري لرمز `401` | نجاح التحويل للمزوّد الاحتياطي عند `503`/`429` وعدم استدعاء الاحتياطي إطلاقاً عند `401` |
| **عامل الفهرسة الخلفي (`Lifespan Worker`)** | `202 Accepted` ثم `completed` | تقطيع المستند وحساب الرموز في الخلفية وإرجاع `503` عند امتلاء الطابور المقيّد |
| **زمن التنفيذ والانضباط الحتمي** | `< 5s` بصفر `sleep` | اجتياز `13/13` اختباراً حتمياً عبر `httpx.ASGITransport` دون اتصال شبكي خارجي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص وسيط `RPM/TPM` الذري وحساب الرموز (10 دقائق)
افحص `TenantRateLimiter` و`DualRateLimitMiddleware` في [`examples/scalability_simulator.py`](examples/scalability_simulator.py)، وتأكد من الآتي:
1. دالة `estimate_request_tokens()` تحسب رموز المطالبة عبر `tiktoken` (`o200k_base`) وتضيف `max_output_tokens`.
2. دالة `check_and_consume()` تتحقق من `rpm_bucket.can_consume()` و`tpm_bucket.can_consume()` معاً قبل الخصم الذري.

### المهمة 2 — التحقق من سياسة التحويل وإسقاط الحمل الفائض (15 دقيقة)
1. تتبّع `BoundedConcurrencyGate.acquire()` وتأكد من إعادة `HTTP 503` مع `Retry-After` و`X-Load-Shed-Reason: concurrency_saturated` عند امتلاء خانات التوازي والانتظار.
2. افحص `ProviderFailoverClient._generate_offline_vcr()` وتأكد من معالجة `429`/`503` بالتحويل للمزوّد الاحتياطي ومعالجة `401` برفع `ProviderAuthError` دون استدعاء الاحتياطي.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ تطبيق `FastAPI` عبر `create_app(ScalabilityConfig(rpm_capacity=2, tpm_capacity=250, max_concurrent=1, ingest_queue_maxsize=2, force_offline=True))`.
2. أرسل طلباً بسلوك `primary_behavior="429"` وتحقق أن الاستجابة جاءت من المزوّد `secondary` مع `fallback_used=True`.
3. أرسل طلباً يتجاوز رصيد `TPM` وتحقق أن رمز الاستجابة `429` وترويسة `x-ratelimit-limit-type` تساوي `"tpm"`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/scalability_simulator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_scalability_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 16

- [ ] تشغيل [`examples/scalability_simulator.py`](examples/scalability_simulator.py) والتحقق من نجاح جميع مسارات `FastAPI ASGI`.
- [ ] اجتياز جميع اختبارات [`tests/test_scalability_checkpoint.py`](tests/test_scalability_checkpoint.py) (`13/13`) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من عزل المستأجرين والتحويل بين المزوّدين.

[العودة إلى صفحة المحطة](README.md)
