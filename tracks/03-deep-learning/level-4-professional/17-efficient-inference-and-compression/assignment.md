# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الاستدلال الفعّال وضغط النماذج (`PTQ/QAT` و`Pruning` و`ONNX Runtime`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات تفوق التكميم لكل قناة و`NF4/FP8` على `Per-Tensor INT8` عند وجود قنوات شاذة، واستعادة دقة `INT4` عبر `QAT (STE)`، وتنفيذ تقليم مهيكل يقلص المعاملات و`FLOPs` فيزيائياً، ثم تصدير النموذج إلى `ONNX Runtime` بتطابق `< 1e-4` واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_compression_inference_checkpoint.py`](tests/test_compression_inference_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عزل قنوات القيم الشاذة** | نسبة خفض `MSE` بين `Per-Tensor` و`Per-Channel` `>= 50x` + تفوق `SQNR` بأكثر من `20 dB` | أثر القنوات الشاذة وحلّها عبر `Per-Channel` و`Blockwise NF4` و`FP8` |
| **استعادة الدقة عبر `QAT (STE)`** | هبوط `INT4 PTQ` بأكثر من `15` نقطة ثم استعادة `QAT (STE)` إلى `>= 90%` | عمل مقدّر `STE` في تكييف الأوزان مع شبكة التكميم الرباعية |
| **التقليم المهيكل مقابل غير المهيكل** | غير المهيكل يبقي `params/FLOPs` ثابتة، والمهيكل يقلصها `>= 45%` بدقة `>= 85%` | الفرق الهندسي بين القناع الصفري وإعادة بناء طبقات `nn.Linear` أصغر |
| **تصدير `ONNX Runtime` و`KV-Cache`** | `max_abs_diff < 1e-4` + نسبة توفير `GQA = 4x` و`GQA+FP8 = 8x` | صحة خط التصدير `onnxscript -> onnxruntime` ودقة حساب `GiB` الثنائي |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (`SQNR` + `QAT` + `Pruning/ONNX`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة القنوات الشاذة ومقدّر `STE` والتقليم المهيكل (10 دقائق)
افحص [`examples/quantization_and_pruning.py`](examples/quantization_and_pruning.py) وأجب عملياً عما يلي:
1. كيف تمر التدرجات عبر الدالة `fake_quant_ste_symmetric` رغم أن دالة `torch.round` غير قابلة للتفاضل؟
2. لماذا انخفض عدد المعاملات والعمليات بأكثر من `60%` عند تقليم `50%` من القنوات المخفية في `physically_prune_mlp_channels`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `per_channel_vs_per_tensor_audit(weight_matrix, bits=8)`:
1. نفّذ التكميم المتماثل على كامل الموتر (`Per-Tensor`) واحسب خطأ `MSE` و`SQNR` على القنوات الطبيعية `weight_matrix[1:]`.
2. نفّذ التكميم المتماثل لكل صف مستقل (`Per-Channel` على المحور `dim=1`) واحسب `MSE` و`SQNR` على القنوات نفسها.
3. أعد قاموساً يحوي `per_tensor_mse` و`per_channel_mse` و`mse_improvement_ratio` وتأكد من أنها تتجاوز `50x` عند حقن قناة شاذة.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/quantization_and_pruning.py --out /tmp/sdc_t03_s17.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_compression_inference_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التحقق من تفوق `Per-Channel` و`NF4` و`FP8` على `Per-Tensor` مع وجود قيم شاذة.
- [ ] التحقق من تطابق نموذج `ONNX` داخل `ONNX Runtime` والفرق بين التقليم غير المهيكل والمهيكل.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_compression_inference_checkpoint.py`](tests/test_compression_inference_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 18: التدريب على نطاق واسع**](../18-training-at-scale/README.md).

[العودة إلى صفحة المحطة](README.md)
