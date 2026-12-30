# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | معماريات الشبكات الالتفافية (CNNs)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الآلي من تطابق الحقل الاستقبالي التحليلي مع دعم تدرجات `PyTorch Autograd`، وإثبات نسبة خفض المعاملات و`MACs` في `DepthwiseSeparableConv2d`، وتدريب معماريات `PlainCNN` و`ResNetPreAct` و`ConvNeXt` متعددة القنوات على أنماط مكانية منزاحة (`16x16`) وإثبات تفوقها على `FlatMLP`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_cnn_architectures_checkpoint.py`](tests/test_cnn_architectures_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مطابقة الحقل الاستقبالي (`Autograd RF`)** | `9x9 == 9` (مكدس `Strided`) و`15x15 == 15` (مكدس `Dilated`) | تطابق معادلة التكرار التحليلية مع الدعم غير الصفري لتدرج `PyTorch` |
| **نسبة خفض `Depthwise-Separable`** | خطأ `< 1e-6` ضد $\frac{1}{C_{\text{out}}} + \frac{1}{k^2}$ وتوفير `> 20x` عند `7x7` | الدقة الهندسية لحساب المعاملات و`MACs` |
| **دقة المعماريات الالتفافية على أنماط منزاحة** | `best_val_acc >= 90%` في `PlainCNN` و`ResNetPreAct` و`ConvNeXt` وتفوق `> +30%` على `FlatMLP` | فاعلية الانحياز الاستقرائي المكاني في التصنيف متعدد القنوات |
| **ثبات الإزاحة (`Translation Equivariance`)** | خطأ إزاحة `< 0.05` وأقل بمقدار `20x` على الأقل من `FlatMLP` | تحقق ثبات التنبؤ عند تحريك النمط داخل الصورة |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (خريطة الحقل الاستقبالي + `MACs` + منحنيات التدريب) |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة الحقل الاستقبالي وكتل `ResNetPreAct` و`ConvNeXt` (10 دقائق)
افحص [`examples/cnn_and_resnet_blocks.py`](examples/cnn_and_resnet_blocks.py) وتأكد من فهمك العملي لما يلي:
1. لماذا ملأنا أوزان `Conv2d` بقيم موجبة ثابتة داخل `measure_empirical_receptive_field` عند التحقق عبر `Autograd`؟
2. كيف يحقق `ConvNeXtBlock` حقلاً استقبالياً واسعاً (`7x7`) بتكلفة معاملات أقل من كتلة `ResNetPreAct` ذات طبقتي `3x3`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل صنف `DownsampleResNetBlock(in_channels, out_channels, stride=2)`:
1. ابنِ المسار الرئيسي عبر `GroupNorm -> GELU -> Conv3x3(stride=stride) -> GroupNorm -> GELU -> Conv3x3(stride=1)`.
2. ابنِ المسار الجانبي (`shortcut`) باستخدام `Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)` عند تغير الأبعاد أو القنوات، وإلا `nn.Identity()`.
3. تحقق من تطابق شكل الخرج `(B, out_channels, H // 2, W // 2)` وتدفق التدرج نحو الدخل.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/cnn_and_resnet_blocks.py --out /tmp/sdc_t03_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_cnn_architectures_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] حساب الحقل الاستقبالي وأبعاد الخرج لأي مكدس التفاف متعدد الطبقات ذي خطوات وتمديدات.
- [ ] بناء كتلة `DepthwiseSeparableConv2d` و`ResNetPreActBlock` و`ConvNeXtBlock` بلغة `PyTorch`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_cnn_architectures_checkpoint.py`](tests/test_cnn_architectures_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 08 — نماذج التسلسلات الزمنية والنصية**](../08-sequence-models/README.md).

[العودة إلى صفحة المحطة](README.md)
