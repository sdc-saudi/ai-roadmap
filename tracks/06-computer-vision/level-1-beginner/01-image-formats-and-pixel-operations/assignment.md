# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | صيغ الصور والعمليات على البكسلات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** ضبط حدود التحويل بين `OpenCV BGR` و`Pillow RGB` وموترات `PyTorch BCHW` المتلاصقة، وتحصين خط الإدخال ضد وسم `EXIF Orientation Tag 6`، وتنفيذ تعديل التعريض في فضاء الضوء الخطي (`IEC 61966-2-1`)، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_image_formats_checkpoint.py`](tests/test_image_formats_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تخطيط الذاكرة و`BGR/RGB`** | `final_tensor_contiguous == True` + `roundtrip_max_abs_err == 0` | سلامة تحويل `HWC` إلى `(1, 3, H, W)` `float32` وقياس أثر خطأ قلب القنوات (`MAE > 10`) |
| **قاتل `EXIF Tag 6` وإصلاحه** | `naive_bbox_iou < 0.10` مقابل `fixed_bbox_iou >= 0.85` | إثبات انهيار الاتجاه والصندوق عند تجاهل `EXIF` واستعادته عبر `ImageOps.exif_transpose` |
| **غاما `sRGB` مقابل الضوء الخطي** | `roundtrip_max_err < 1e-12` + `naive_luminance_drop_pct > 50%` | دقة معادلتي `IEC 61966-2-1` وإثبات تعتيم المتوسط الساذج مقابل المزج الخطي (`0.7354`) |
| **ثبات اللون و`CLAHE`** | `hsv_hue_drift_norm < 0.03` + `clahe_contrast_gain >= 2.0` | تفوّق `HSV`/`CIELAB` تحت الظل ورفع التباين والإنتروبيا عبر `cv2.createCLAHE` |
| **تصدير التشخيص `--out`** | نجاح الخروج `0` + توقيع `PNG` صالح (`\x89PNG`) | توليد الشبكة التشخيصية `2x3` من سطر الأوامر دون أخطاء أو تحذيرات |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — تحليل الذاكرة ووسم `EXIF` (10 دقائق)
افحص [`examples/pixel_and_netpbm_lab.py`](examples/pixel_and_netpbm_lab.py) وأجب عملياً عن السؤالين التاليين:
1. لماذا يُعيد `torch.from_numpy(rgb_uint8).permute(2, 0, 1).is_contiguous()` القيمة `False`؟ وما الذي يفعله `.contiguous()` في الذاكرة؟
2. عند تحميل صورة هاتف بوسم `EXIF Orientation = 6` عبر `cv2.imread(..., cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)`، كيف يتغيّر شكل المصفوفة ولماذا ينهار `IoU`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `linear_exposure_adjust(rgb_uint8, stops)`:
1. حوّل الصورة من `uint8` إلى `sRGB` ضمن `[0, 1]` ثم إلى الضوء الخطي عبر `srgb_to_linear`.
2. اضرب الشدة الخطية بعامل التعريض الفيزيائي $2^{\text{stops}}$ مع تقييد الناتج ضمن `[0, 1]`.
3. أعد التشفير عبر `linear_to_srgb` وأرجع مصفوفة `uint8` مطابقة للشكل الأصلي.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/pixel_and_netpbm_lab.py --out /tmp/sdc_t06_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_image_formats_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز الفوري بين `OpenCV BGR` و`Pillow RGB` وتخطيط `PyTorch (B, C, H, W)` المتلاصق.
- [ ] التحصين الدائم ضد وسم `EXIF Orientation` واستخدام الضوء الخطي عند عمليات المزج الفيزيائي.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_image_formats_checkpoint.py`](tests/test_image_formats_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 02 — مكتبة OpenCV ومعالجة الصور**](../02-opencv-and-image-processing/README.md).

[العودة إلى صفحة المحطة](README.md)
