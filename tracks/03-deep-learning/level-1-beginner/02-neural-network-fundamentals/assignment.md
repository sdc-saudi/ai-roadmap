# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أساسيات الشبكات العصبية

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تصحيح وتطبيق صيغ التهيئة الحافظة للتباين (`Xavier/Glorot` مقابل `Kaiming/He`) عبر شبكة `PyTorch` من `12` طبقة، وإثبات ظاهرة موت `ReLU` كمياً، وبناء كتلة `SwiGLU` ومقارنتها بباقي دوال التفعيل، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_nn_fundamentals_checkpoint.py`](tests/test_nn_fundamentals_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صحة صيغتي `Xavier` و`Kaiming`** | تطابق $\sqrt{2/(n_{\text{in}}+n_{\text{out}})}$ وتمايزها عن `LeCun` | التأكد من عدم الخلط بين `Glorot/Xavier` و`LeCun` على الطبقات غير المربعة |
| **استقرار التباين عبر `12` طبقة** | تلاشي `bad_small` (`< 1e-4`) وانفجار `bad_large` (`> 100`) مقابل $O(1)$ لتهيئة `Xavier/Kaiming` | بقاء انحراف التفعيلات والتدرجات الخلفية مستقراً عبر العمق |
| **ظاهرة العصبونات الميتة (`Dying ReLU`)** | موت `ReLU >= 85%` مقابل `0%` مع `GELU/SiLU/SwiGLU` | إثبات هشاشة `ReLU` أمام صدمة الانحياز السالب مقابل نعومة التفعيلات الحديثة |
| **كتلة `SwiGLU` ومقارنة `Ring-XOR`** | دقة التحقق `>= 88%` وتطابق عدد المعاملات | صحة أبعاد ومعاملات `SwiGLUFFN` وتقارب جميع التفعيلات على حدود غير خطية |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) + `0` ملفات متروكة | تصدير اللوحة ثلاثية المحاور دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل التباين عبر العمق وظاهرة `Dying ReLU` (10 دقائق)
افحص [`examples/mlp_forward_activations.py`](examples/mlp_forward_activations.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يختلف الانحراف المعياري لصيغة `Glorot/Xavier` عن `LeCun` في الطبقة المستطيلة `(128 -> 32)`؟
2. كيف تسمح مشتقة `SiLU` و`GELU` غير الصفرية في المنطقة السالبة القريبة من الصفر باستعادة العصبون بعد صدمة انحياز سالبة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_calibrated_swiglu_block(in_dim, hidden_dim, out_dim)`:
1. أنشئ ثلاث طبقات خطية `w_gate` و`w_value` و`w_out` مهيّأة عبر `nn.init.kaiming_normal_` مع تصفير الانحيازات.
2. نفّذ التمرير الأمامي $\text{SwiGLU}(x) = (\text{SiLU}(x W_g) \odot (x W_v)) W_o$ داخل `nn.Module` وأرجعه.
3. تحقّق من صحة أبعاد الخرج وعدد المعاملات الكلي `(2 * in_dim * hidden_dim + 2 * hidden_dim + hidden_dim * out_dim + out_dim)`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/mlp_forward_activations.py --out /tmp/sdc_t03_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_nn_fundamentals_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] اشتقاق `Xavier/Glorot` و`Kaiming/He` والتمييز الرياضي والعملي بينهما وبين `LeCun`.
- [ ] بناء كتلة `SwiGLU` وتفسير سبب تفوّق `GELU/SiLU/SwiGLU` ضد موت العصبونات.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_nn_fundamentals_checkpoint.py`](tests/test_nn_fundamentals_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 03 — دوال الخسارة والمحسّنات**](../03-losses-and-optimizers/README.md).

[العودة إلى صفحة المحطة](README.md)
