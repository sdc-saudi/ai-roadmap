# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مكتبة OpenCV ومعالجة الصور

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إتقان تفكيك نوى الالتفاف القابلة للفصل عبر `SVD` و`cv2.sepFilter2D`، والمقارنة الكمية بين `GaussianBlur` و`bilateralFilter` و`Canny`، وبناء خط فحص عيوب مورفولوجي مقاوم لتدرّج الإضاءة، وتقويم بطاقة مائلة عبر `ORB + RANSAC Homography`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_opencv_processing_checkpoint.py`](tests/test_opencv_processing_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التفاف قابل للفصل (`SVD`)** | `max_abs_diff < 1e-4` + `measured_speedup > 1.2x` | تطابق `cv2.sepFilter2D` مع `cv2.filter2D` و`scipy.ndimage` وتحقيق تسريع فعلي على `CPU` |
| **الترشيح الثنائي و`Canny`** | `bilateral_edge_retention > gaussian + 0.15` + `Canny P/R >= 0.85` | إثبات حفظ الحواف الحادة وارتفاع `PSNR` ودقة كاشف `Canny` |
| **فحص العيوب المورفولوجي** | `detected_defect_count == 4` + `max_centroid_err_px < 2.0` + `< 50ms` | فشل `Otsu` الشاملة مقابل نجاح `Top-Hat + Opening + connectedComponentsWithStats` |
| **`ORB + RANSAC` ومنع التعرّج** | `ransac_corner_reproj_err_px < 2.5` مقابل `ls > 15.0` + `INTER_AREA < 15.0` | عزل `25%` تطابقات شاذة وتقويم البطاقة بدقة وتفوّق `INTER_AREA` عند التصغير |
| **تصدير التشخيص `--out`** | نجاح الخروج `0` + توقيع `PNG` صالح (`\x89PNG`) | توليد الشبكة التشخيصية `2x3` من سطر الأوامر دون أخطاء أو تحذيرات |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل الكلفة والمفاضلة المعمارية (10 دقائق)
افحص [`examples/opencv_filters_and_morph.py`](examples/opencv_filters_and_morph.py) وأجب عملياً عن السؤالين التاليين:
1. لماذا انخفض `PSNR` في `GaussianBlur` قليلاً رغم تنعيم المناطق المسطحة، بينما قفز `PSNR` في `bilateralFilter` بفارق كبير؟
2. متى تفضّل خط `Top-Hat + Opening + connectedComponentsWithStats` الذي يعمل في `< 5ms` على `CPU` بدلاً من تدريب شبكة كشف أجسام عميقة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `detect_dark_scratches_blackhat(surface_u8, min_area=20)`:
1. استخدم نواة إهليلجية (`cv2.MORPH_ELLIPSE`) بحجم `(25, 25)` مع **`cv2.MORPH_BLACKHAT`** لعزل الخدوش الداكنة تحت الإضاءة المتدرجة.
2. طبّق عتبة `Otsu` ثم `cv2.MORPH_OPEN` لإزالة الضوضاء النقطية.
3. استخرج عدد العيوب وصناديقها عبر `cv2.connectedComponentsWithStats` مع تصفية المساحات الأصغر من `min_area`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/opencv_filters_and_morph.py --out /tmp/sdc_t06_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_opencv_processing_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تفكيك نوى الالتفاف القابلة للفصل والتحقق من تطابقها العددي وتسريعها.
- [ ] التمييز العملي بين `Gaussian` و`Bilateral` و`Top-Hat` و`Black-Hat` و`RANSAC Homography` و`INTER_AREA`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_opencv_processing_checkpoint.py`](tests/test_opencv_processing_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 03 — استخراج الميزات وتكثير البيانات**](../03-feature-extraction-and-augmentation/README.md).

[العودة إلى صفحة المحطة](README.md)
