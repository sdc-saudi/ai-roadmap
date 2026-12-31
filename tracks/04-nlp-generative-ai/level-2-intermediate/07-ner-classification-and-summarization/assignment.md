# الواجب التطبيقي — المحطة 07: `NER, Classification & Sequence Labeling`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`)
> **الهدف:** تنفيذ محاذاة وسوم `BIO` للرموز الفرعية باستخدام `-100`، والتحقق من مطابقة خوارزميتي `Forward LogSumExp` و`Viterbi` في `LinearChainCRF` للحساب الشامل (`Brute-Force`)، وإثبات فخ `Token Accuracy` مقابل `Strict Entity Span F1`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل مختبر `BERT + Linear-Chain CRF` المحلي:**
   شغّل [`examples/ner_classify_summarize.py`](examples/ner_classify_summarize.py) وراجع انقسام الجملة العربية `"أطلقت أرامكو السعودية مشروعاً في الرياض ونيوم"` إلى رموز فرعية، وتطابق `logZ` و`Viterbi` بدقة `< 1e-4`، وهبوط الانتقالات غير القانونية من `> 20` إلى `0`.
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `align_and_strict_span_f1_challenge()` لمحاذاة وسوم `BIO` على قائمة `word_ids` بإسناد `-100` للمقاطع التكميلية والرموز الخاصة، ثم حساب `Strict Entity Span F1` مقابل `Token Accuracy`.
3. **الخطوة 3 — اختبار تعطيل قيود `BIO` في `LinearChainCRF`:**
   أنشئ نسخة `LinearChainCRF(num_tags=7, enforce_bio_constraints=False)` وقارن عدد الانتقالات غير القانونية (`count_illegal_bio_transitions`) على انبعاثات مشوّشة مقابل النسخة المقيّدة (`enforce_bio_constraints=True`).
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل بوابة اختبارات المحطة وتأكد من اجتياز جميع الحالات بحتمية كاملة بلا شبكة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تعيين `-100` حصرياً لرمزي `[CLS]` و`[SEP]` وجميع المقاطع الفرعية التكميلية، مع بقاء عدد الوسوم الفعالة مساوياً تماماً لعدد الكلمات الأصلية.
- [ ] التحقق من أن `crf_log_partition_bruteforce_diff < 1e-4` و`crf_viterbi_bruteforce_score_diff < 1e-4`.
- [ ] إثبات حجب `100%` من الانتقالات غير القانونية (`crf_illegal_transitions == 0`) وتحقق فخ التقييم (`token_accuracy > 0.80` و`strict_span_f1 == 0.0` على النطاقات المبتورة).
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_ner_crf_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- وسّع `BIO_LABELS` لتشمل فئة التواريخ (`B-DATE` و`I-DATE`) وحدّث دالة `build_bio_constraint_masks()`، ثم تأكد من استمرار حجب `100%` من الانتقالات غير القانونية عبر فئات الكيانات الأربع.

---

[العودة إلى صفحة المحطة](README.md)
