# حزمة البداية — `Fine-tune and benchmark advanced model`

حزمة `PyTorch` معيارية (`l3_peft_pkg`) لمشروع المستوى المتقدم تُجري ضبطاً دقيقاً ومقارنة معيارية حقيقية فوق شبكة أساسية حديثة من نوع **`Pre-Norm RMSNorm + SwiGLU`** متعددة الطبقات:

1. **الشبكة الأساسية ومجموعة البيانات (`backbone.py`):** بناء `PreNormSwiGLUBackbone` و`SwiGLUClassifier` (مع إسقاطات `gate_proj` و`up_proj` و`down_proj`) ونموذج طالب مدمج `CompactStudentClassifier`، إلى جانب مولّد بيانات مجال مصدري ومجال مستهدف منزاح منخفض الرتبة.
2. **استراتيجيات التكييف والتقطير والحفظ الآمن (`peft_and_kd.py`):** مقارنة `Full Fine-Tuning` مقابل **`LoRA` (`r = 4` مع إثبات دمج الأوزان `< 1e-5`)** مقابل **`DoRA` (`r = 4` بفصل المقدار والاتجاه)**، تليها مرحلة تقطير المعرفة (`Teacher -> Compact Student`) باللوجيتات المليّنة والميزات الوسيطة، مع محاسبة دقيقة لذاكرة `BF16 / QLoRA NF4 + AdamW` وحفظ محوّل `SafeTensors` فقط والنموذج المدمج مع بصمات `SHA-256`.
3. **نقطة التشغيل الموحّدة (`run_l3_benchmark.py`):** واجهة طرفية تصدر تقرير `Pydantic v2` (`L3PEFTBenchmarkReport`) وتدعم خيارات `--artifacts-dir` و`--report-json` و`--seed`.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`torch` و`safetensors` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- `l3_peft_pkg/backbone.py` — الشبكة الأساسية `Pre-Norm RMSNorm + SwiGLU` والطالب المدمج ومجموعة بيانات الانزياح المجالي.
- `l3_peft_pkg/peft_and_kd.py` — محوّلات `LoRALinear` و`DoRALinear` والضبط الكامل والتقطير ومحاسبة `VRAM` وتدقيق `SafeTensors` وتقرير `Pydantic v2`.
- `l3_peft_pkg/run_l3_benchmark.py` — نقطة التشغيل الموحّدة من الطرفية.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 l3_peft_pkg/run_l3_benchmark.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. وسّع المقارنة المعيارية لرتب `LoRA` و`DoRA` عبر `r = 2, 4, 8, 16` وارسم منحنى الدقة مقابل حجم ملف المحوّل بصيغة `SafeTensors`.
2. أضف فحص خطافات `Forward / Backward` ومقياس `Integrated Gradients` للتحقق من استقرار التدرجات والميزات الحاسمة قبل التكييف وبعده.
3. صدّر تقرير `L3PEFTBenchmarkReport` عبر `--report-json` وأرفق بصمات `SHA-256` لملفي المحوّل والنموذج المدمج في سجل `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
