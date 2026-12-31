# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التجزئة الدلالية وتجزئة الكائنات

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتدريب شبكة `U-Net` فعلية في `PyTorch` على مشاهد شديدة الاختلال (`< 4%` للفئة النادرة)، وإثبات تفوّق خسارة `Dice + Focal` على `Cross-Entropy` العادية، وحساب `mIoU` و`Boundary F1` بشكل آمن من `NaN`، وفصل الكائنات المتلامسة عبر `cv2.watershed` و`masks_to_boxes`، ثم اجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_segmentation_checkpoint.py`](tests/test_segmentation_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **اختلال البيانات ومعمارية `U-Net`** | نسبة الفئة النادرة `< 0.04` ومخرج `[2, 3, 64, 64]` | وجود اختلال حقيقي وتنفيذ فعلي لشبكة ترميز وفك ترميز بوصلات تخطٍّ |
| **تفوّق `Dice + Focal` على `CE`** | `rare_IoU >= 0.65` وفارق `> +0.15` في `IoU` و`> +0.10` في `BF1` | إنقاذ الفئة النادرة من الانهيار الكامل تحت `Cross-Entropy` غير الموزونة |
| **تقييم `mIoU` و`Boundary F1` الآمن من `NaN`** | استبعاد `absent_artifact` دون `NaN` + نجاح القناع الفارغ | حساب دقيق لمصفوفة الالتباس والحدود المورفولوجية عند غياب فئات |
| **فصل الكائنات المتلامسة عبر `Watershed`** | `naive_CC < 4` و`watershed == 4` و`mean_Dice >= 0.85` | استرداد العدد الحقيقي للأجسام المتلامسة واستخراج `4` صناديق محيطة |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل انهيار `Cross-Entropy` وفصل الأجسام المتلامسة (15 دقيقة)
افحص [`examples/segmentation_and_instances.py`](examples/segmentation_and_instances.py) وأجب عملياً:
1. لماذا انهار `rare_IoU` إلى `0.00` في نموذج `Plain CE U-Net` بينما قفز فوق `0.74` و`Boundary F1` فوق `0.94` عند استخدام الخسارة المركبة `Dice + Focal` مع نفس الأوزان الابتدائية؟
2. كيف يحدد `cv2.distanceTransform` مراكز الأجسام المتلامسة لإنشاء بذور `sure_fg` قبل تشغيل `cv2.watershed`، وماذا يحدث لو خفضنا عتبة المسافة من `0.55` إلى `0.15`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `binary_tversky_loss(probs, targets, alpha=0.3, beta=0.7, smooth=1.0)`:
1. احسب `tp` و`fp` و`fn` التفاضلية على مصفوفة الاحتمالات المستمرة `probs` والأقنعة الأرضية `targets`.
2. احسب معامل `Tversky` وفق الصيغة `(tp + smooth) / (tp + alpha * fp + beta * fn + smooth)` ثم أرجع `1.0 - tversky`.
3. تحقق عددياً من أن الخسارة تُعاقب السلبيات الكاذبة (`FN`) أشد من الإيجابيات الكاذبة (`FP`) عندما `beta > alpha`، وأنها تطابق `Soft Dice` تماماً عندما `alpha == beta == 0.5`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/segmentation_and_instances.py --out /tmp/sdc_t06_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_segmentation_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم دور وصلات التخطي (`Skip Connections`) في استعادة الحدود المكانية الدقيقة داخل `U-Net`.
- [ ] التمييز العملي بين `Unweighted CE` و`Focal` و`Soft Dice / Tversky` تحت اختلال الفئات الحاد.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_segmentation_checkpoint.py`](tests/test_segmentation_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 07b — الكشف مفتوح المفردات وSAM 2**](../07b-open-vocabulary-detection-and-sam2/README.md).

[العودة إلى صفحة المحطة](README.md)
