# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | نقل التعلّم في الرؤية الحاسوبية

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات أثر قفل طبقات `BatchNorm2d` المجمدة في وضع `.eval()` وتطبيق الضبط الدقيق ثنائي المرحلة بمعدل تعلّم تفاضلي (`AdamW`)، وتفعيل `MixUp` و`CutMix` مع معايرة `TTA`، وترقية دقة محول الرؤية `ViT` من `32×32` إلى `64×64` عبر الاستيفاء التكعيبي ثنائي الأبعاد واجتياز `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_vision_transfer_checkpoint.py`](tests/test_vision_transfer_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **قفل `BatchNorm` والنقل ثنائي المرحلة** | `stage1_bn_drift == 0.0` و`two_stage_acc >= 0.85` وتفوّق `+0.12` | حماية الإحصاءات التراكمية وتفوّق `Diff-LR AdamW` على التدريب من الصفر وفخ `BN` |
| **تكثير `MixUp`/`CutMix` ومعايرة `TTA`** | أهداف ناعمة مجموعها `1.0` و`tta_ece < single_view_ece` | صحة تشكيل الموترات في `transforms.v2` وتحسّن المعايرة الاحتمالية بمتوسط المشاهد |
| **استيفاء موضع `ViT` ثنائي الأبعاد وتدرج الرموز** | تحويل `[1, 17, 64]` إلى `[1, 65, 64]` ونسبة `49.0x` عند `224px` | عمل `ViT` و`ConvNeXt` و`ResNet18` بلا اتصال ونجاح الترقية من `32×32` إلى `64×64` |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تحليل فخ `BatchNorm` واستيفاء تضمين الموضع في `ViT` (10 دقائق)
افحص [`examples/vision_transfer_learning.py`](examples/vision_transfer_learning.py) وأجب عملياً:
1. لماذا تغيّرت قيم `running_mean` و`running_var` بأكثر من `0.50` في النموذج المجمّد رغم ضبط `requires_grad = False` على جميع أوزان الشبكة الأساسية؟
2. لماذا يجب فصل الرمز الأول `[CLS]` قبل إعادة تشكيل تضمينات الموضع إلى مصفوفة ثنائية الأبعاد لإجراء الاستيفاء التكعيبي `bicubic` عند رفع دقة الصورة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `configure_stage2_differential_finetuning(model, lr_head=1e-2, backbone_lr_mult=0.1)`:
1. جمّد جميع معاملات `model` أولاً (`requires_grad = False`)، ثم افك تجميد أوزان الالتفاف في `model.stage2` ومعاملات رأس التصنيف `model.head` فقط (مع إبقاء معاملات `BatchNorm2d` مجمدة).
2. ضع النموذج في وضع التدريب ثم اقفل جميع طبقات `BatchNorm2d` المجمدة في وضع `.eval()` عبر `lock_frozen_batchnorm_eval(model)`.
3. أنشئ وأعد قاموسَي مجموعات المعاملات لمحسّن `AdamW`: المجموعة الأولى لمعاملات `stage2` المفتوحة بمعدل `lr_head * backbone_lr_mult`، والمجموعة الثانية لمعاملات `head` بمعدل `lr_head`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/vision_transfer_learning.py --out /tmp/sdc_t06_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vision_transfer_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب الفرق بين تجميد التدرجات (`requires_grad = False`) وقفل الإحصاءات التراكمية (`bn.eval()`).
- [ ] فهم أثر `MixUp` و`CutMix` و`TTA` في الحد من فرط التخصيص وتحسين معايرة الاحتمالات على البيانات المحدودة.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_vision_transfer_checkpoint.py`](tests/test_vision_transfer_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المتوسط — كشف الأجسام وتجزئتها وتتبعها**](../project-object-detection-tracking-prototype/README.md).

[العودة إلى صفحة المحطة](README.md)
