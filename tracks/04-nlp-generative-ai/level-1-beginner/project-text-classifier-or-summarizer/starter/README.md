# حزمة البداية — `Text Classifier or Summarizer` (حزمة الفرز والتصنيف اللغوي ثنائي اللغة)

حزمة معيارية ثنائية اللغة (`nlp_triage_pkg`) لمشروع المستوى المبتدئ في مسار **اللغة والذكاء التوليدي**؛ تجمع التطبيع العربي الواعي بالمهمة، وتدقيق انعدام تسرب شبه المكررات عبر `rapidfuzz` والتقسيم المجموعي، ومقارنة خط أساس متناثر قوي (`Char(3-5)+Word TF-IDF` + `LogisticRegression`) مع نموذج **`transformers.BertForSequenceClassification`** مدمج بلا شبكة وحفظ **`SafeTensors` + بصمة `SHA-256`**، وتدقيق السلوك عبر اختبارات **`CheckList`** وشرائح الفصحى واللهجات السعودية/الخليجية والمصرية والتبديل اللغوي.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`torch` و`transformers` و`tokenizers` و`scikit-learn` و`rapidfuzz` و`safetensors` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- `nlp_triage_pkg/dataset_and_norm.py` — مجموعة بيانات التذاكر ثنائية اللغة (`360` تذكرة عبر `4` نوايا وشرائح `MSA` و`Saudi/Gulf` و`Egyptian` و`Code-Switch` و`English`) + المطبّع العربي الواعي بالمهمة + دالة تدقيق التسرب `assert_no_near_duplicate_leakage()`.
- `nlp_triage_pkg/models.py` — مقطّع `Rust BPE` محلي + مصنّف `Char(3-5)+Word TF-IDF + LogisticRegression` + مصنّف `BertForSequenceClassification` (`BertConfig` مدمج) مع تدريب `AdamW` وحفظ/استعادة `SafeTensors` وبصمة `SHA-256` وتطابق `logits`.
- `nlp_triage_pkg/evaluate.py` — محرك التقييم الشامل (`Macro/Micro-F1`، اختبارات `CheckList` للنفي والتبديل اللغوي، تقرير شرائح الفصحى ضد اللهجات، وتقرير `Pydantic v2` `NLPTriageReport` مع واجهة طرفية).

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 nlp_triage_pkg/evaluate.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف مرحلة **تلخيص استخلاصي (`Extractive Summarizer`)** مبنية على أوزان `Char+Word TF-IDF` لتلخيص التذاكر الطويلة وتقييم الملخصات عبر `ROUGE-L` و`chrF++`.
2. وسّع مجموعة اختبارات `CheckList` بإضافة اختبارات الأخطاء الإملائية العربية (`Typos`) والتبديل بين الأرقام الهندية والعربية (`٠١٢٣` مقابل `0123`).
3. صدّر تقرير `NLPTriageReport` بصيغة `JSON` عبر خيار `--report-json` وأدرجه كبوابة قبول آلية في `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
