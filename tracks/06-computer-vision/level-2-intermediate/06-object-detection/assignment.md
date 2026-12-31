# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | كشف الأجسام (`Object Detection`)

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات التدرج الصفري لخسارة `1 - IoU` مقابل تقارب `GIoU`/`CIoU` عبر `torch.autograd`، ومقارنة `torchvision.ops.batched_nms` بعملية `NMS` العمياء للفئات، وتشغيل `FeaturePyramidNetwork` وتعيين `FCOS` ومطابقة `DETR` الثنائية مع تقييم `COCO mAP@[0.50:0.95]`، ثم اجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_object_detection_checkpoint.py`](tests/test_object_detection_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **إثبات التدرج للصناديق المنفصلة** | `IoU grad == 0.0` و`GIoU final >= 0.85` و`CIoU final >= 0.90` | تجمد `1 - IoU` مقابل تقارب `GIoU` و`CIoU` وضبط نسبة الأبعاد |
| **تفوّق `batched_nms` المميّز للفئات** | `batched_recall == 1.0 > agnostic_recall` عند `cross_class_iou > 0.55` | الحفاظ على الأجسام المتراكبة من فئات مختلفة ومنع حذفها خطأً |
| **هرم `FPN` و`FCOS` ومطابقة `DETR`** | أشكال `P3/P4/P5` دقيقة + تطابق `1 إلى 1` فريد + تفوّق `COCO mAP` | سلامة البنية متعددة المقاييس والمطابقة الثنائية وتقييم `10` عتبات |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح + خلوّ من تسريب طباعة الدفتر | توليد اللوحة الثلاثية نظيفاً من سطر الأوامر |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — فحص التدرجات والمطابقة الثنائية (15 دقيقة)
راجع [`examples/detector_and_nms.py`](examples/detector_and_nms.py) وأجب عملياً:
1. لماذا يظلّ الصندوق المتنبأ به ثابتاً تماماً عند تصفير `IoU` تحت خسارة `1 - IoU`، وكيف يعالج حدّ الإغلاق في `GIoU` وحدّ مسافة المركز ونسبة الأبعاد في `CIoU` هذا التجمّد؟
2. لماذا تنخفض `COCO mAP@[0.50:0.95]` في التنبؤات الكثيفة الخام (`raw_dense`) عندما تتفاوت درجات الثقة بين المشاهد، وكيف تستعيدها كل من `batched_nms` ومطابقة `DETR` الثنائية؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `gaussian_soft_nms_single_class(boxes, scores, sigma=0.5, score_thresh=0.10)`:
1. كرّر اختيار الصندوق ذي الثقة القصوى في كل خطوة وأضفه إلى القائمة المحتفظ بها.
2. احسب `box_iou` بين الصندوق الفائز وبقية الصناديق المتبقية.
3. بدلاً من الحذف القاسي (`score = 0`)، طبّق الاضمحلال الغاوسي المستمر `scores = scores * torch.exp(-(ious ** 2) / sigma)` واحذف فقط الصناديق التي تهبط ثقتها دون `score_thresh`.
4. تحقق من أن الصندوق المتجاور من نفس الفئة يحتفظ بثقة مخفّضة موجبة بدلاً من حذفه نهائياً.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/detector_and_nms.py --out /tmp/sdc_t06_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_object_detection_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم السبب الرياضي لانعدام تدرج `1 - IoU` وتفوّق `GIoU`/`CIoU` للصناديق المنفصلة.
- [ ] التمييز العملي بين `batched_nms` و`NMS` الأعمى للفئات، وبين تعيين `FPN`/`FCOS` ومطابقة `DETR` الثنائية.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_object_detection_checkpoint.py`](tests/test_object_detection_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 07 — التجزئة الدلالية وتجزئة الكائنات**](../07-semantic-and-instance-segmentation/README.md).

[العودة إلى صفحة المحطة](README.md)
