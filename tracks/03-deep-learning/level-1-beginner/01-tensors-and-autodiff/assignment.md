# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الموترات والتفاضل التلقائي

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إتقان تخطيط ذاكرة الموترات في `PyTorch` (`Strides` و`contiguous` و`einsum`)، وبناء حارس أبعاد يمنع البث الصامت `(B, 1) - (B,)`، والتحقق العددي عبر `torch.autograd.gradcheck`، وإعادة إنتاج فخاخ `Autograd` الثلاثة وتصحيح مشتقة `0**p`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_tensors_autodiff_checkpoint.py`](tests/test_tensors_autodiff_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **هندسة الذاكرة و`einsum`** | `view_shares_storage == True` + `einsum_max_diff < 1e-5` | تطابق خطوات `.transpose()` وتخصيص `.contiguous()` ومطابقة `einsum` مع `bmm` |
| **الدقة العددية (`FP32/BF16/FP16`)** | طفوح وانحدار `float16` مقابل ثبات نطاق `bfloat16` | إثبات تفوق `bfloat16` في المدى الديناميكي وتفوق `float32` في دقة الجزء العشري |
| **حارس البث الصامت (`MSE Guard`)** | تضخّم الخطأ `> 50x` عند `(B, 1) - (B,)` + رفع `ValueError` | رصد البث الصامت إلى `(B, B)` ومنعه عبر فحص صريح للأبعاد |
| **إصلاح `0**p` و`gradcheck`** | `gradcheck_passed == True` + `vjp_fd_max_abs_err < 1e-7` | سلامة `Value(0.0)**0.5` بلا `ZeroDivisionError` ومطابقة `VJP` مع الفروق المركزية |
| **فخاخ `Autograd` الثلاثة و`--out`** | تحقق الفخاخ الثلاثة + ملف `PNG` صالح (`\x89PNG`) | إثبات `RuntimeError` للتعديل في المكان، تصفير `detach()`، ونمو `grad_fn` عند التسريب |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل الذاكرة وفخاخ `Autograd` (10 دقائق)
افحص [`examples/tensor_autodiff_engine.py`](examples/tensor_autodiff_engine.py) وأجب عملياً عن السؤالين التاليين:
1. لماذا يفشل `transposed.view(-1)` بينما ينجح `transposed.contiguous().view(-1)`؟
2. ما الفرق في الذاكرة بين `total_loss += step_loss` و`total_loss += step_loss.detach().item()` عبر ألف خطوة تدريب؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `safe_huber_loss_with_gradcheck(preds, targets, delta=1.0)`:
1. تحقّق صراحةً من تساوي `preds.shape == targets.shape` وارفع `ValueError` عند أي اختلاف لمنع البث الصامت.
2. احسب خسارة `Huber` التفاضلية بدقة `torch.float64` عبر خطأ `r = preds - targets`.
3. أرجع الخسارة القياسية وتحقّق منها عبر `torch.autograd.gradcheck`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/tensor_autodiff_engine.py --out /tmp/sdc_t03_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_tensors_autodiff_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] حساب فهرس الذاكرة من `storage_offset` و`stride` والتمييز بين العمليات صفرية النسخ وعمليات النسخ.
- [ ] منع البث الصامت في دوال الخسارة وتجنّب فخاخ `Autograd` الثلاثة وتطبيق `zero_grad(set_to_none=True)` عند تراكم التدرجات عبر الدفعات.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_tensors_autodiff_checkpoint.py`](tests/test_tensors_autodiff_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 01b — أساسيات PyTorch 2.x وتدفقات GPU**](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md).

[العودة إلى صفحة المحطة](README.md)
