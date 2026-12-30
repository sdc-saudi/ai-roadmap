# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | بناء الانتشار العكسي برمجياً

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنفيذ الانتشار العكسي المصفوفي لدفعة `(B=16, D)` عبر شبكة `Linear -> SiLU/GELU -> Linear -> CrossEntropyLoss` ومطابقة `torch.autograd.grad` لكل من `X` و`W1` و`b1` و`W2` و`b2` بدقة `< 1e-6`، وبناء `torch.autograd.Function` مخصص يجتاز `torch.autograd.gradcheck` في `float64`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_backprop_checkpoint.py`](tests/test_backprop_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مطابقة `torch.autograd.grad` الدفعية (`B=16`)** | خطأ مطلق `< 1e-6` على **جميع الموترات الخمسة** (`X, W1, b1, W2, b2`) | صحة أبعاد وتبديل المصفوفات وتدرج المدخلات $\nabla_X$ لكل من `SiLU` و`GELU` |
| **الفروق المنتهية المركزية (`float64`)** | خطأ نسبي `< 1e-7` على جميع الموترات الخمسة | تطابق الصياغة التحليلية مع المشتقة العددية دون اعتماد على `autograd` |
| **دالة `torch.autograd.Function` مخصصة** | اجتياز `torch.autograd.gradcheck` في `float64` + خطأ `< 1e-12` أمام `PyTorch` | سلامة `BatchedLinearSiLUFunction.forward` و`backward` لكل من `x` و`weight` و`bias` |
| **سلامة التحديث الدفعي** | هبوط الخسارة بأكثر من `60%` خلال `30` خطوة تحديث | فاعلية التدرجات المحسوبة يدوياً في تقليص دالة الخسارة فعلياً |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) + `0` ملفات متروكة | تصدير لوحة الأخطاء النسبية ومعايير التدرج دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص قاعدة السلسلة المصفوفية وتدرج المدخلات (10 دقائق)
افحص [`examples/manual_backprop_gradcheck.py`](examples/manual_backprop_gradcheck.py) وتأكد من فهمك العملي لما يلي:
1. كيف تتطابق أبعاد $\nabla_{W_2} = A_1^\top \nabla_{Z_2}$ و$\nabla_{A_1} = \nabla_{Z_2} W_2^\top$ عندما تكون $A_1 \in \mathbb{R}^{16 \times 12}$ و$W_2 \in \mathbb{R}^{12 \times 4}$؟
2. لماذا نحفظ `sig = torch.sigmoid(z)` داخل `ctx.save_for_backward` بدلاً من إعادة حساب `sigmoid` مرة ثانية في `backward()`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل صنف `CustomBatchedGELUFunction(torch.autograd.Function)`:
1. نفّذ `forward(ctx, x, weight, bias)` لحساب $Z = X W + b$ وتطبيق $\text{GELU}(Z) = Z \cdot \Phi(Z)$ مع حفظ الموترات الضرورية في `ctx.save_for_backward`.
2. نفّذ `backward(ctx, grad_output)` باستخدام المشتقة الدقيقة $\phi'_{\text{GELU}}(z) = \Phi(z) + z \cdot \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$ وإرجاع `(grad_x, grad_weight, grad_bias)`.
3. اختبر الدالة فوراً عبر `torch.autograd.gradcheck` على مدخلات `float64` وتأكد من إرجاع `True`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/manual_backprop_gradcheck.py --out /tmp/sdc_t03_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_backprop_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] اشتقاق وتنفيذ الانتشار العكسي لدفعة `(B, D)` كاملة بما يشمل تدرج المدخلات $\nabla_X$ والانحيازات والأوزان.
- [ ] بناء دالة `torch.autograd.Function` مخصصة والتحقق منها عبر `torch.autograd.gradcheck` في دقة `float64`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_backprop_checkpoint.py`](tests/test_backprop_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 05 — حلقات التدريب في PyTorch**](../05-training-loops/README.md).

[العودة إلى صفحة المحطة](README.md)
