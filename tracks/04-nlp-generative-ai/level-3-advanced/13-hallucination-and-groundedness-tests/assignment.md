# الواجب التطبيقي — `Hallucination & Groundedness Verification (NLI, Semantic Entropy & AURC)`

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** اختبار حساسية مصنّف `BertForSequenceClassification` ثنائي اللغة على ادعاءات رقمية ونفي عربي جديد، وبناء دالة تنقية للادعاءات (`filter_supported_claims`) تحذف الادعاءات المتناقضة وغير المدعومة قبل إرسال الإجابة.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/hallucination_groundedness_suite.py`](examples/hallucination_groundedness_suite.py) وافحص دقة مصنّف `NLI` ومقارنة الانتروبيا الدلالية (`H_SE`) ومعايرة `ECE` ومنحنى `AURC`.
2. **الخطوة 2:** أضف دليلاً عربياً جديداً حول سياسة الاسترجاع أو الفوترة مع إجابتين (ملتزمة ومهلوسة رقمياً) وتأكد عبر `verify_claims_with_nli` أن البوابة تُرجع `PASS` للأولى و`BLOCK_AND_ABSTAIN` للثانية.
3. **الخطوة 3:** جرّب تغيير معامل العتبة `entailment_equivalence_threshold` في `compute_semantic_entropy` بين `0.35` و`0.75` وراقب أثره على عدد العناقيد الدلالية في حالة إعادة الصياغة العربية مقابل الاختلاق المعرفي.
4. **الخطوة 4:** أكمل خلية التحدي (`# TODO`) في [`notebook.ipynb`](notebook.ipynb) لتصفية الادعاءات غير المدعومة وإعادة بناء إجابة نظيفة أو الامتناع الآمن، ثم شغّل حزمة `tests/test_hallucination_checkpoint.py`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] تقسيم الإجابات المركّبة عربياً وإنجليزياً إلى ادعاءات ذرية تحفظ الأرقام والكيانات التنظيمية.
- [ ] هبوط خسارة تدريب `BertForSequenceClassification` وتحقيق دقة تحقق محجوزة لا تقل عن `75%`.
- [ ] إثبات أن الانتروبيا الدلالية لإعادة الصياغة (`H_SE < 0.05`) أقل بفارق كبير من الاختلاق المعرفي.
- [ ] التحقق من معايرة `ECE` و`AURC >= Oracle AURC` ونجاح التشغيل والاختبارات محلياً:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/hallucination_groundedness_suite.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_hallucination_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- اختبر استبدال النموذج المدمج على بطاقة `Colab T4 GPU` بنموذج مفتوح مدرّب مسبقاً مثل `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` وقارن زمن الاستدلال ودقة التناقضات العربية المعقدة.

---

[العودة إلى صفحة المحطة](README.md)
