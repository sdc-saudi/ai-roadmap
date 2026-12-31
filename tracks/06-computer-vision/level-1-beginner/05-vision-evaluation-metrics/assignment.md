# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مقاييس التقييم في الرؤية الحاسوبية

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** حساب `COCO mAP@[0.50:0.95]` باستيفاء `101` نقطة وتفصيل الأحجام عبر `torchvision.ops.box_iou`، وبناء مقيّم تجزئة آمن من `NaN` (`mIoU` و`Dice` و`Boundary F1`)، وتطبيق معايرة تحجيم الحرارة (`ECE`) وتقطيع تشوهات `cv2` الخمس، ثم اجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_vision_metrics_checkpoint.py`](tests/test_vision_metrics_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **معيار `COCO mAP@[.50:.95]`** | `10` عتبات + `dup_FP_delta > 0.02` + `AP_large > AP_small` | صحة استيفاء `101` نقطة وعقوبة التكرارات وتفصيل الأحجام |
| **تجزئة آمنة من `NaN` و`Boundary F1`** | استبعاد `rare_void` دون `NaN` + نجاح حالة القناع الفارغ | حساب `mIoU` و`Dice` و`Boundary F1` المورفولوجي دون انهيار عددي |
| **معايرة الحرارة وشرائح `cv2`** | `acc_after == acc_before` + هبوط `NLL` و`ECE` + `5` شرائح تشويه | حفظ دقة `Top-1` مع خفض المبالغة في الثقة وكشف تدهور التشوهات |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح + خلوّ من `Station 05 Notebook` | توليد اللوحة الثلاثية نظيفاً من سطر الأوامر |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل أخطاء التقييم الحرجة (10 دقائق)
افحص [`examples/vision_metrics_suite.py`](examples/vision_metrics_suite.py) وأجب عملياً:
1. لماذا يظلّ ترتيب التنبؤات الفائزة (`Top-1 Accuracy`) ثابتاً حرفياً قبل وبعد القسمة على درجة الحرارة $T^*$ بينما يتغير `NLL` و`ECE` بشكل ملموس؟
2. كيف يتعامل الكود مع فئة `rare_void` عندما تكون غائبة تماماً (`0` بكسل حقيقة أرضية و`0` بكسل تنبؤ)، ولماذا يختلف ذلك عن حالة وجود `TP=0` مع `FN > 0`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `selective_accuracy_at_coverage(probs, labels, conf_threshold=0.80)`:
1. احسب أقصى احتمال `conf` والتنبؤ `pred` لكل عينة في مصفوفة الاحتمالات المعايرة `probs`.
2. رشّح العينات المقبولة تلقائياً (`conf >= conf_threshold`) واحسب نسبة التغطية `coverage` ودقة العينات المقبولة `selective_accuracy` ومعدل التحويل للمراجعة البشرية `abstention_rate`.
3. أرجع قاموس التقرير وتحقق من أن رفع عتبة الثقة يرفع الدقة الانتقائية على حساب التغطية.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل في أقل من `4` ثوانٍ:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/vision_metrics_suite.py --out /tmp/sdc_t06_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_vision_metrics_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `AP@50` و`COCO mAP@[0.50:0.95]` وتأثير معاقبة التنبؤات المكررة بوصفها `FP`.
- [ ] حساب `mIoU` و`Dice` و`Boundary F1` بشكل آمن من `NaN`، وتطبيق معايرة تحجيم الحرارة وشرائح تشوهات `cv2`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_vision_metrics_checkpoint.py`](tests/test_vision_metrics_checkpoint.py) بنسبة `100%`، ثم تتويج المستوى في [**مشروع المستوى المبتدئ — مصنّف صور مع تقييم متكامل**](../project-image-classifier-and-evaluation/README.md).

[العودة إلى صفحة المحطة](README.md)
