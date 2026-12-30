# حزمة البداية — خط التعلّم العميق القابل للتوسع (`scalable_dl_pkg`)

حزمة `Python / PyTorch` قابلة للتثبيت (`pyproject.toml` مع نقطة الدخول الطرفية `sdc-dl-release`) تنفّذ دورة إنتاج كاملة لمشروع المستوى المحترف في مسار التعلّم العميق:

1. **`data_and_model.py`:** توليد وتحميل مجموعة بيانات متعددة الشرائح (`cohort_riyadh` و`cohort_jeddah` و`cohort_dammam`) مع **تجزئة تدفقية كاملة `SHA-256`** تكشف أي تلاعب في الصفوف الذيلية، وبناء شبكة **`Pre-Norm nn.RMSNorm + SwiGLU`** مُدرَّبة عبر **`torch.amp.autocast(bfloat16)` وتجميع التدرجات الدقيق (`Gradient Accumulation K=2`)**.
2. **`compress_and_export.py`:** تكييف **`LoRA (r=4)`** ودمج الأوزان صفري الكلفة (`< 1e-5`)، وتدقيق التكميم التناظري لكل قناة **`Per-Channel INT8`**، وحفظ الأوزان الآمن بصيغة **`SafeTensors`** مع بيان `SHA-256`، والتصدير إلى **`ONNX Runtime`** عبر `onnxscript` مع بوابة تطابق عددي (`max_abs_diff < 1e-4`).
3. **`audit_and_cli.py` و`cli.py`:** تقييم حي حقيقي لفجوة العدالة بين الشرائح من تنبؤات النموذج الفعلية، وقياس متانة **`FGSM` ($L_\infty$)** ومعايرة **`ECE`** وفواصل **`Student-t`** متعددة البذور، وتدقيق بطاقة النموذج وامتثال **`SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`** برموز خروج حتمية (`0` للاعتماد و`1` للرفض).

## التشغيل السريع

```bash
# تثبيت الحزمة محلياً في وضع التطوير (اختياري)
pip install -e .

# تشغيل خط الإطلاق والضغط والتدقيق كاملاً
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 -m scalable_dl_pkg.cli --work-dir /tmp/sdc_t03_p4_run --json

# تشغيل حزمة اختبارات القبول الخمسة من مجلد المشروع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v ../tests/test_capstone.py
```
