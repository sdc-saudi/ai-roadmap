# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تصدير `ONNX` وتكميم `INT8` وإزالة انحراف التجهيز

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من كفاءة الالتفاف العمقي القابل للفصل، وتصدير شبكة رؤية حقيقية عبر `torch.onnx.export` وتكميمها فعلياً عبر `onnxruntime.quantization.quantize_dynamic`، وإثبات التطابق العددي للرسم المدمج التجهيز (`Baked ONNX`) أمام انحراف `BGR` و`uint8`، وإكمال تحدي المتعلّم `# TODO` للتكميم لكل قناة، واجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_edge_onnx_checkpoint.py`](tests/test_edge_onnx_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **وفرة الالتفاف العمقي القابل للفصل** | `compute_reduction_x >= 7.5` | التحقق من صحة معادلة تقليص `MACs` مقابل الالتفاف القياسي |
| **تكميم `ONNX Runtime INT8` الفعلي** | حجم `INT8 <= 0.55× FP32` و`Cosine >= 0.995` و`acc_delta <= 0.05` | إثبات تقليص حقيقي للبايتات وتكافؤ عددي ودقة محفوظة عبر `InferenceSession` |
| **كشف انحراف التجهيز وحله بالرسم المدمج** | هبوط `BGR >= 25%` و`baked_max_abs_diff < 1e-4` و`baked_acc >= 90%` | إثبات خطورة انحراف القنوات وتحصين الخدمة بإدخال خام `uint8 RGB` |
| **تصدير الشبكة التشخيصية ثلاثية اللوحات** | توقيع `PNG` صالح بحجم `> 10 KB` و`0` تحذيرات | توليد لوحة المقارنة والتشخيص حتمياً ونظيفاً |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل فروق التكميم وانحراف التجهيز (10 دقائق)
افحص [`examples/edge_conv_int8_optimizer.py`](examples/edge_conv_int8_optimizer.py) وأجب عملياً:
1. لماذا حققت طبقة `nn.Linear` في رأس الشبكة نسبة ضغط كبيرة (`~3.35×`) عند تشغيل `quantize_dynamic` مقارنة بالطبقات الالتفافية وحدها؟
2. كيف منع تغليف التحويل `uint8 -> float32` وتطبيع `ImageNet` داخل `BakedPreprocessEdgeNet` حدوث أخطاء ترتيب القنوات والتوسيع الصامت؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `quantize_per_channel_symmetric_int8(weights)`:
1. لكل قناة إخراج $c$ في مصفوفة أوزان رباعية الأبعاد `(C_out, C_in, K, K)`، احسب معامل التحجيم المستقل $s_c = \max(|W_c|) / 127$ (مع تفادي القسمة على الصفر).
2. كمّم كل قناة إلى `int8` داخل النطاق `[-127, 127]` ثم أعد فك التكميم إلى `float32`.
3. قارن خطأ `RMSE` الناتج من التكميم **لكل قناة (`Per-Channel`)** أمام التكميم **لكامل الموتر (`Per-Tensor`)** على موتر يحتوي قناة شاذة بقيم أكبر `20×`، وتحقق من أن `per_channel_rmse < per_tensor_rmse * 0.5`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/edge_conv_int8_optimizer.py --out /tmp/sdc_t06_s16.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v -W error::pytest.PytestWarning tests/test_edge_onnx_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تصدير نموذج `PyTorch` إلى `ONNX` وتكميمه عبر `onnxruntime.quantization` وقياس الحجم والتكافؤ الرقمي.
- [ ] دمج خطوات التجهيز داخل رسم `ONNX` لمنع انحراف `BGR/RGB` و`uint8/float32` في الإنتاج.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_edge_onnx_checkpoint.py`](tests/test_edge_onnx_checkpoint.py) بنسبة `100%` قبل الانتقال إلى [**المحطة 17 — قياس وتحليل الأداء في الوقت الحقيقي**](../17-real-time-performance-profiling/README.md).

[العودة إلى صفحة المحطة](README.md)
