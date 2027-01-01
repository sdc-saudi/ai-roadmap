# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التنميط الفعلي عبر `torch.profiler` ونموذج `Roofline` و`SAHI`

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من تنميط مراحل خط الرؤية باستخدام `torch.profiler.profile`، وحساب نموذج `Roofline` لتوسّع `CNN` الخطي مقابل `ViT` التربيعي، وإثبات استعادة الأهداف الدقيقة `10×10` عبر `SAHI` و`torchvision.ops.batched_nms`، وإكمال تحدي المتعلّم `# TODO`، واجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_realtime_profiler_sahi_checkpoint.py`](tests/test_realtime_profiler_sahi_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تنميط `torch.profiler` عبر الدقات** | تسجيل المراحل الثلاث + `>= 4` عمليات `CPU` فعلية | إثبات استخدام `torch.profiler` الحقيقي دون أزمنة عشوائية |
| **نموذج `Roofline` (`CNN` مقابل `ViT`)** | `CNN` `~16×` و`ViT > 1.35× CNN` عند `64 -> 256` | إثبات التوسّع فوق الخطي لانتباه `ViT` وحساب الكثافة الحسابية $I$ |
| **استعادة الأهداف الدقيقة عبر `SAHI`** | الكامل `Recall <= 30%` مقابل `SAHI-25%` `Recall >= 90%` و`Precision >= 85%` | إثبات تفوق التقسيم المتداخل و`batched_nms` ومنحنى باريتو للتداخل |
| **تصدير الشبكة التشخيصية ثلاثية اللوحات** | توقيع `PNG` صالح بحجم `> 10 KB` و`0` تحذيرات | توليد لوحة `Roofline` و`SAHI` و`Profiler` حتمياً |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — قراءة مخرجات `torch.profiler` ومنحنى باريتو (8 دقائق)
افحص [`examples/vision_latency_profiler.py`](examples/vision_latency_profiler.py) وأجب عملياً:
1. لماذا انهار استدعاء الكاشف (`Recall = 0%`) عند تقليص الإطار `256×256` إلى `64×64`، وكيف غيّر تقسيم `SAHI` النتيجة؟
2. عند أي نقطة على محور الكثافة الحسابية $I$ يصبح تسريع عرض نطاق الذاكرة أهم من زيادة قدرة الحساب `TFLOP/s`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_sahi_tile_grid_and_budget(img_h, img_w, tile_size, overlap_ratio, ms_per_tile)`:
1. احسب خطوة الإزاحة `step = max(1, int(round(tile_size * (1.0 - overlap_ratio))))`.
2. ولّد جميع إحداثيات الشرائح `(x1, y1, x2, y2)` مع ضمان تغطية الحافة اليمنى والسفلية للإطار بالكامل دون تجاوز أبعاده.
3. احسب العدد الكلي للشرائح والزمن المتوقع `estimated_ms = len(tiles) * ms_per_tile` ومعدل الإطارات الأقصى `max_fps = 1000.0 / estimated_ms`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (7 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_latency_profiler.py --out /tmp/sdc_t06_s17.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v -W error::pytest.PytestWarning tests/test_realtime_profiler_sahi_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استخدام `torch.profiler.profile` و`record_function` لتحديد المرحلة الأكثر كلفة فعلياً.
- [ ] التمييز بين العمليات المقيّدة بالذاكرة والمقيّدة بالحساب عبر نموذج `Roofline`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_realtime_profiler_sahi_checkpoint.py`](tests/test_realtime_profiler_sahi_checkpoint.py) بنسبة `100%` قبل الانتقال إلى [**المحطة 18 — نشر خطوط معالجة الفيديو**](../18-video-pipeline-deployment/README.md).

[العودة إلى صفحة المحطة](README.md)
