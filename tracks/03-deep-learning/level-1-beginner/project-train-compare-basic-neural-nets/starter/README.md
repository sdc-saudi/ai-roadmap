# حزمة البداية — `Train and compare basic neural nets`

حزمة `PyTorch` معيارية (`neural_bench_pkg`) لمشروع المستوى المبتدئ تقارن ثلاث معماريات عصبية (`LinearBaseline` و`ReLUMLP` و`ResidualSiLUMLP`) على بيانات حلقية غير خطية خالية تماماً من غشّ تسرب الميزة الشعاعية $r^2 = x_0^2 + x_1^2$، مع بوابة إلزامية لاختبار حفظ دفعة واحدة وتوقف مبكر يحفظ أفضل نقطة فحص عبر `SafeTensors` مع بصمة `SHA-256` وتقرير `Pydantic v2`.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`torch` و`safetensors` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- `neural_bench_pkg/dataset.py` — مولّد الحلقات غير الخطية ثلاثية الفئات ومدقّق انعدام تسرب $r^2$ و`Dataset/DataLoader` (`Train / Val / Locked Test`).
- `neural_bench_pkg/models.py` — تعريف `LinearBaseline` و`ReLUMLP` و`ResidualSiLUMLP` (`Pre-Norm LayerNorm` + وصلة متبقية + `SiLU` + `Dropout`) بميزانية معاملات متكافئة.
- `neural_bench_pkg/trainer.py` — محرك التدريب `AdamW + SequentialLR(LinearLR, CosineAnnealingLR) + clip_grad_norm_` وبوابة الدفعة الواحدة وحفظ `SafeTensors` وبصمة `SHA-256` ونموذج `NeuralBenchmarkReport`.
- `neural_bench_pkg/run_benchmark.py` — نقطة التشغيل الموحّدة من الطرفية مع خيار تصدير التقرير بصيغة `JSON`.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 neural_bench_pkg/run_benchmark.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف معمارية رابعة بكتلة `SwiGLU` ضمن نفس ميزانية المعاملات (`~2.75k`) وقارن دقتها على `Locked Test`.
2. أضف منحنى معايرة الاحتمالات (`Expected Calibration Error`) لمقارنة ثقة التنبؤات بين `ReLUMLP` و`ResidualSiLUMLP`.
3. صدّر تقرير `NeuralBenchmarkReport` إلى ملف `JSON` عبر خيار `--report-json` وأدرجه في سجل تجارب `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
