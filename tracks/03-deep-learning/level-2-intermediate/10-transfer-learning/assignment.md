# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | نقل التعلّم والضبط الدقيق والتصدير الإنتاجي

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنفيذ تدريب مسبق وحفظ `SafeTensors` وتكييف ثنائي المراحل بمعدلات تعلّم تفاضلية مع إثبات ضرورة تجميد `BatchNorm.eval()`، وتجربة `torch.amp.autocast(bfloat16)` وتشخيص خطافات الأعطال و`detect_anomaly()`، والتحقق من تطابق التصدير إلى `ONNX Runtime` بدقة `< 1e-4`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_transfer_learning_checkpoint.py`](tests/test_transfer_learning_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تفوّق نقل التعلّم على التدريب من الصفر** | دقة المصدر `>= 90%` وتفوّق المرحلتين على `Scratch` بهامش `>= 8%` ودقة ضبط `>= 85%` | إعادة توظيف فعلي لأوزان `SafeTensors` المحفوظة على مجال مستهدف شحيح (`24` عينة) |
| **ثبات الأوزان وإثبات `BatchNorm.eval()`** | انجراف أوزان المرحلة 1 `== 0.0`، وانجراف `BN eval == 0.0` مقابل `BN train > 0.10` | منع فساد الإحصائيات الجارية في الشبكة الأساسية عند التكييف |
| **الدقة المختلطة `BF16` وتشخيص الأعطال** | `fp16` ينعدم/يطفح و`bf16` يحفظ النطاق، و`detect_anomaly` والخطافات تقتنص العطل | فهم سبب `GradScaler` مع `fp16` وإتقان رصد `NaN` والانفجار عبر الخطافات |
| **تصدير `SafeTensors` و`ONNX Runtime`** | بصمة `SHA-256` صالحة (`64` محرفاً) وتطابق `ONNX Runtime` بدقة `< 1e-4` | جاهزية التصدير الإنتاجي الآمن الخالي من `pickle` |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (منحنيات التكييف + خطافات الأعطال + تطابق `ONNX`) |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص تجميد `BatchNorm` وخطافات الأعطال وتصدير `ONNX` (8 دقائق)
افحص [`examples/transfer_learning_stages.py`](examples/transfer_learning_stages.py) وأجب عملياً عما يلي:
1. لماذا تغيّر المتوسط الجاري `running_mean` في `BatchNorm1d` رغم ضبط `requires_grad=False` على جميع معاملات الشبكة الأساسية؟
2. ما الفرق الهندسي بين نطاق `bfloat16` ونطاق `float16`، ومتى يصبح `GradScaler` إلزامياً؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_differential_lr_param_groups(model, lr_backbone, lr_head)`:
1. اجمع المعاملات القابلة للتدريب (`p.requires_grad`) من `model.backbone` في مجموعة أولى بمعدل تعلّم `lr_backbone` واضمحلال وزن `1e-2`.
2. اجمع المعاملات القابلة للتدريب من `model.head` في مجموعة ثانية بمعدل تعلّم `lr_head` واضمحلال وزن `1e-3`.
3. تحقّق من تكوين `torch.optim.AdamW` بمجموعتين مستقلتين وأن نسبة معدلَي التعلّم تساوي تماماً `lr_head / lr_backbone = 10.0`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/transfer_learning_stages.py --out /tmp/sdc_t03_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_transfer_learning_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم تسلسل نقل التعلّم الآمن: تدريب مسبق -> حفظ `SafeTensors` -> مجسّ خطي مع `BatchNorm.eval()` -> فك تجميد جزئي بمعدلات تفاضلية.
- [ ] توظيف `torch.amp.autocast(bfloat16)` وخطافات `PyTorch` و`torch.autograd.detect_anomaly()` وتصدير `ONNX Runtime`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_transfer_learning_checkpoint.py`](tests/test_transfer_learning_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المتوسط**](../project-transfer-learn-cnn-or-transformer/README.md).

[العودة إلى صفحة المحطة](README.md)
