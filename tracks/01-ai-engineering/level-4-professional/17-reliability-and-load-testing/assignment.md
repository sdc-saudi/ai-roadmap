# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الاعتمادية واختبارات التحمل

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء منظومة اختبار تحمل غير متزامن لبث `HTTP/SSE` فوق `FastAPI` و`StreamingASGITransport` لقياس `TTFT` و`TPOT` ومئينيات `numpy` الحقيقية، وتكميم فجوة `Cache-Hit` مقابل `Cache-Busting`، وتطبيق تنبيهات معدل الحرق متعددة النوافذ وفق `Google SRE` مع مرجع `Locust` نظيف.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_load_slo_checkpoint.py`](tests/test_load_slo_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **قياس `TTFT` و`TPOT` الحقيقي عبر `StreamingASGITransport`** | `0 < TTFT < E2E` و`TPOT > 0` | بث إطارات `SSE` تدريجياً دون تجميع الجسم الكامل وبصفر `asyncio.sleep` |
| **دقة المئينيات عبر `numpy.percentile`** | تطابق تام (`p50`/`p95`/`p99`) | التحقق من مطابقة `compute_percentiles()` لمخرجات `numpy.percentile` مباشرةً |
| **فجوة `Cache-Hit` مقابل `Cache-Busting`** | `cost_multiplier == 20x` و`TTFT` أعلى | إثبات تضخم `TTFT p95` والتكلفة عند إيقاف الذاكرة المخبّأة |
| **حقن الأعطال وإفشال `SLO`** | `503` و`429` و`partial_stream_error` | رصد الأخطاء الثلاثة بما فيها أخطاء منتصف البث وإرجاع `slo_passed == False` |
| **تنبيهات `Google SRE` متعددة النوافذ** | `SEV1_PAGE` و`SEV2_TICKET` ومنع التذبذب | تفعيل `SEV1_PAGE` (`1h/5m >= 14.4x`) و`SEV2_TICKET` (`6h/30m >= 6.0x`) وإخماد التنبيه عند تعافي النافذة القصيرة |
| **عقد `examples/locustfile.reference.py`** | صالح نحوياً وبمهام موزونة | التحقق عبر `AST` من وجود `AISSEServiceUser` ومهام البث والذاكرة المخبّأة وفحص الصحة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `StreamingASGITransport` وبث `SSE` (10 دقائق)
افحص `StreamingASGITransport` و`create_streaming_app()` في [`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py)، وتأكد من الآتي:
1. إطارات `data: {"event": "token", ...}` تُدفع عبر الطابور إلى `httpx.AsyncByteStream` فور صدورها مما يضمن `ttft_ms < e2e_ms`.
2. أخطاء منتصف البث (`partial_stream_error`) تُلتقط داخل حلقة `resp.aiter_lines()` وتُحتسب ضمن `error_rate`.

### المهمة 2 — التحقق من تنبيهات `Google SRE` ومرجع `Locust` (15 دقيقة)
1. افحص `evaluate_multi_window_burn_rate()` وتحقق من حساب `remaining_budget_pct` وشرط تأكيد النافذتين (`1h` مع `5m`، و`6h` مع `30m`).
2. راجع [`examples/locustfile.reference.py`](examples/locustfile.reference.py) وتأكد من توزيع الأوزان بين المسار المتنوع (`@task(4)`) والمسار المخبّأ (`@task(1)`).

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ تطبيق بث `create_streaming_app(fault_indices={1, 3}, default_fault_mode="partial_stream_error")` وشغّل `run_sse_load_test(app=app, total_requests=8, concurrency=4, slo=SLOConfig(max_error_rate=0.05))` وتحقق أن `errors == 2` و`slo_passed is False`.
2. اختبر `evaluate_multi_window_burn_rate()` بحالة حرق `6.5x` على نافذتي `6h` و`30m` وتحقق أن النتيجة `"SEV2_TICKET"`.
3. اختبر حالة تعافٍ (`window_1h_error_rate=0.02`, `window_5m_error_rate=0.0002`, `window_6h_error_rate=0.008`, `window_30m_error_rate=0.0005`) وتحقق أن النتيجة `"OK"`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/load_and_slo_tester.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_load_slo_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 18

- [ ] تشغيل [`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py) ومقارنة `Cache-Hit` مقابل `Cache-Busting`.
- [ ] اجتياز جميع اختبارات [`tests/test_load_slo_checkpoint.py`](tests/test_load_slo_checkpoint.py) (`12/12`) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) وفهم تنبيهات `Google SRE` متعددة النوافذ.

[العودة إلى صفحة المحطة](README.md)
