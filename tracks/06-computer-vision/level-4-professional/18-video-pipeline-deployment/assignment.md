# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | خطوط الفيديو الحية والضغط الخلفي وخدمة `FastAPI` والمراقبة

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من كبح الكمون عبر المخزن الحلقي `Drop-Oldest` على إطارات `OpenCV` حقيقية، وتشغيل خدمة `FastAPI` بصرية دون اتصال عبر `httpx.ASGITransport` مع تصحيح `EXIF` ومقاييس `Prometheus` وتتبع `OpenTelemetry`، وإكمال تحدي المتعلّم `# TODO`، واجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_video_pipeline_deployment_checkpoint.py`](tests/test_video_pipeline_deployment_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **كبح الضغط الخلفي (`Drop-Oldest`)** | `max_depth <= 2` و`p95 < 100 ms` وحداثة أفضل من `Drop-Newest` و`FIFO` | إثبات استقرار الذاكرة وحداثة الإطارات مقابل انفجار `Unbounded FIFO` |
| **خدمة `FastAPI ASGI` وتصحيح `EXIF`** | `/healthz` و`/readyz` و`inspect` `200`، وقلب `80×48 -> 48×80`، ورفض التالف برمز `400` | التحقق من العقود `Pydantic v2` ومعالجة صور الهواتف المقلوبة |
| **مقاييس `Prometheus` وتتبع `OpenTelemetry`** | وجود `vision_frames_processed_total` و`histogram` وجميع مقاطع `OTel` الأربع | التحقق من قابلية المراقبة الكاملة بسجل معزول دون تصادم |
| **تصدير الشبكة التشخيصية ثلاثية اللوحات** | توقيع `PNG` صالح بحجم `> 10 KB` و`0` تحذيرات | توليد لوحة الضغط الخلفي وشلال `OTel` ومنحنى `FPS` |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — تحليل سلوك السياسات الثلاث ومقاطع التتبع (10 دقائق)
افحص [`examples/bounded_video_pipeline.py`](examples/bounded_video_pipeline.py) وأجب عملياً:
1. لماذا حققت سياستا `drop_oldest` و`drop_newest` نفس عدد الإطارات المسقطة (`12` إطاراً)، ومع ذلك تفوقت `drop_oldest` بوضوح في `p95_e2e_lag_ms` (`68 ms` مقابل `92 ms`) وفي `mean_freshness_gap_frames`؟
2. ما المخاطر التشغيلية لتسجيل مقاييس `Prometheus` في السجل العام بدلاً من تمرير `CollectorRegistry()` مخصص لكل نسخة خدمة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل صنف `DropOldestBackpressureGuard`:
1. نفّذ دالة `push(frame_id, arrival_ms)` داخل مخزن حلقي `deque` بسعة `max_size` بحيث تسقط أقدم إطار وتزيد عداد `dropped` عند الامتلاء.
2. نفّذ دالة `pop()` لإرجاع أقدم إطار متاح داخل المخزن أو `None` إذا كان فارغاً.
3. نفّذ دالة `health_snapshot(drop_warn_ratio=0.25)` التي تعيد `produced` و`dropped` و`drop_ratio` و`queue_depth` وعلم الإنذار المنطقي `backpressure_alert = drop_ratio >= drop_warn_ratio`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/bounded_video_pipeline.py --out /tmp/sdc_t06_s18.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v -W error::pytest.PytestWarning tests/test_video_pipeline_deployment_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `Unbounded FIFO` و`Drop-Oldest` و`Drop-Newest` وأثر كل منها على الكمون والحداثة.
- [ ] اختبار خدمة `FastAPI` بصرية محلياً عبر `httpx.ASGITransport` مع `ImageOps.exif_transpose` و`Prometheus` و`OpenTelemetry`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_video_pipeline_deployment_checkpoint.py`](tests/test_video_pipeline_deployment_checkpoint.py) بنسبة `100%` قبل الانتقال إلى [**المحطة 19 — الخصوصية وسلامة أنظمة الرؤية**](../19-privacy-and-vision-safety/README.md).

[العودة إلى صفحة المحطة](README.md)
