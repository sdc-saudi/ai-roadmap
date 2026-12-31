# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أساسيات تصنيف الصور

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** فحص هرم الميزات (`stride 4` و`8` و`16` و`32`) وحساب `MACs`/`FLOPs` في `torchvision.models` (`weights=None`)، وتنفيذ تجربة اختصار الخلفية (`Clever Hans`) بين نموذجين التفافيين في `PyTorch`، وكشف الاختصار كمياً عبر `Grad-CAM`، ثم اجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_image_classification_checkpoint.py`](tests/test_image_classification_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **هرم الميزات `torchvision.models`** | `strides == [4, 8, 16, 32]` + `MobileNetV3 < ResNet18 < ConvNeXt` | صحة خطّافات الاستخراج وتدرّج المعاملات و`MACs` دون تحميل أوزان من الشبكة |
| **انهيار `Clever Hans` مقابل التعميم** | `shortcut_drop >= 0.45` مقابل `robust_shift_acc >= 0.88` | إثبات انهيار النموذج الاختصاري عند تبديل العلامة وثبات النموذج المتين |
| **إسناد `Grad-CAM` الحقيقي** | `shortcut_corner > robust_corner + 0.08` + `robust_fg > shortcut_fg + 0.15` | كشف تركّز النموذج الاختصاري على الزاوية مقابل تركّز المتين على الجسم الأمامي |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح + خلوّ من تسرب `Station 04 Notebook` | توليد اللوحة الثلاثية نظيفاً من سطر الأوامر |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — تحليل هرم الميزات ومعادلة `MACs` (10 دقائق)
افحص [`examples/shape_classifier_basics.py`](examples/shape_classifier_basics.py) وأجب عملياً:
1. لماذا ينخفض عدد العمليات التحليلية (`MACs`) في **`mobilenet_v3_small`** مقارنةً بهيكل **`resnet18`** بأكثر من `15` ضعفاً رغم تشابه خطوات الهرم `[4, 8, 16, 32]`؟
2. ماذا يحدث لخريطة `Grad-CAM` لو اشتققت التدرج من `F.softmax(logits, dim=1)[0, c]` بدلاً من الدرجة الخام `logits[0, c]`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `flag_shortcut_suspects(model, split, corner_threshold=0.22)`:
1. احسب خريطة `Grad-CAM` لكل صورة في العينة عبر `s04_mod.compute_gradcam(model, model.last_conv, ...)`.
2. احسب نسبة الكتلة الواقعة داخل `corner_masks[i]` مقارنةً بمجموع طاقة الخريطة.
3. أرجع قاموس تدقيق يضم `mean_corner_ratio` و`flagged_indices` وعلماً منطقياً `is_shortcut_risk`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح التام في أقل من `4` ثوانٍ:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/shape_classifier_basics.py --out /tmp/sdc_t06_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_image_classification_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم أثر `groups` في الالتفاف العمقي على `MACs`/`FLOPs` وموازنة `MobileNetV3` مقابل `ResNet-18` و`ConvNeXt-Tiny`.
- [ ] التحقق العملي من انهيار نموذج `Clever Hans` تحت انزياح العلامة اللونية وكشفه رياضياً عبر `Grad-CAM`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_image_classification_checkpoint.py`](tests/test_image_classification_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 05 — مقاييس التقييم في الرؤية الحاسوبية**](../05-vision-evaluation-metrics/README.md).

[العودة إلى صفحة المحطة](README.md)
