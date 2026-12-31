# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | استخراج الميزات وتكثير البيانات

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء خط تكثير بيانات متزامن للأهداف باستخدام `torchvision.transforms.v2` (`tv_tensors`)، والتحقق من تطبيع الكتل المتداخلة `2x2 L2-Hys` في `HOG` مقارنةً بمكتبة `cv2.HOGDescriptor` و`ORB`، وبناء مدقق تسرب بصري عبر `pHash`/`dHash` يمنع تسرّب اللقطات شبه المكررة بين التدريب والتحقق، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_features_augmentation_checkpoint.py`](tests/test_features_augmentation_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مزامنة `transforms.v2`** | `stale_flip_box_iou < 0.15` مقابل `sync_flip_box_iou >= 0.99` | إثبات انهيار التسميات عند تحويل الصورة وحدها واستقرار `IoU` و`SanitizeBoundingBoxes` مع `tv_tensors` |
| **واصف `2x2 L2-Hys HOG` و`ORB`** | `dim == 1764` + `dimmed_cos >= 0.98` + `vert_vs_horiz < 0.35` | مطابقة `cv2.HOGDescriptor` وإثبات المناعة الضوئية والتمييز الاتجاهي ومطابقة `ORB` الثنائية |
| **كاشف التسرب `pHash`** | `4/4` عناقيد + `P = 1.0` و`R = 1.0` + `grouped_leak_pairs == 0` | فصل اللقطات شبه المكررة (`JPEG`/`Crop`/`Brightness`) عن المشاهد المستقلة ومنع التسرب بالكامل |
| **تصدير التشخيص `--out`** | نجاح الخروج `0` + توقيع `PNG` صالح (`\x89PNG`) | توليد الشبكة التشخيصية `1x3` من سطر الأوامر دون أخطاء أو تحذيرات |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل أخطاء `transforms.v2` والتسرب البصري (10 دقائق)
افحص [`examples/hog_and_augmentation.py`](examples/hog_and_augmentation.py) وأجب عملياً عن السؤالين التاليين:
1. ماذا يحدث لقناع التجزئة `tv_tensors.Mask` إذا مرّرت `fill=232` كرقم مفرد إلى `v2.RandomAffine` بدلاً من القاموس `fill={tv_tensors.Image: 232, tv_tensors.Mask: 0}`؟
2. لماذا نستبعد مركّبة `DC` عند الفهرس `[0, 0]` قبل حساب وسيط معاملات `DCT` في بصمة `pHash`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `audit_train_val_visual_leakage(train_imgs, val_imgs, threshold=10)`:
1. احسب بصمة `pHash` لكل صورة في `train_imgs` و`val_imgs` باستخدام `compute_phash`.
2. أوجد جميع الأزواج `(i, j)` التي تقل فيها مسافة هامينغ `hamming_distance` عن أو تساوي `threshold`.
3. أرجع قاموس تقرير يتضمن عدد الأزواج المتسربة وقائمتها ونسبة صور التحقق المصابة بالتسرب.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/hog_and_augmentation.py --out /tmp/sdc_t06_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_features_augmentation_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] مزامنة `tv_tensors.Image` و`tv_tensors.BoundingBoxes` و`tv_tensors.Mask` داخل `torchvision.transforms.v2` دون تلوّث حدود الأقنعة.
- [ ] التمييز بين تطبيع كتل `2×2 L2-Hys` الحقيقي وخطأ تطبيع الخلية المفردة، وكشف التسرب البصري عبر `pHash` و`dHash`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_features_augmentation_checkpoint.py`](tests/test_features_augmentation_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 04 — أساسيات تصنيف الصور**](../04-image-classification-basics/README.md).

[العودة إلى صفحة المحطة](README.md)
