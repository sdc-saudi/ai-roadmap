# الواجب التطبيقي — المحطة 01: `Text Normalization and Tokenization`

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)
> **الهدف:** اختبار مفاضلة التطبيع الواعي بالمهمة (`search_recall` مقابل `morphology_ner_preserving`)، وإكمال تحدي المتعلّم في [`notebook.ipynb`](notebook.ipynb)، والتحقق من اجتياز بوابة `pytest` بنسبة `100%`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل المختبر وحفظ الرسم التشخيصي:**
   شغّل [`examples/arabic_bpe_tokenizer.py`](examples/arabic_bpe_tokenizer.py) مع الخيار `--out` وراجع أرقام استدعاء البحث، ونسبة تصادم الأزواج الصرفية، ومعدّل تجزئة الرموز (`Token Fertility`) لكل من `Rust ByteLevel BPE` و`Rust WordPiece` و`Rust Unigram LM` و`tiktoken o200k_base`.
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `audit_profile_and_fertility()` لحساب استدعاء البحث ونسبة التصادم ومعدّل تجزئة الرموز لملف تطبيع مخصص.
3. **الخطوة 3 — تجربة حجم القاموس (`vocab_size`):**
   أعد تشغيل `run_tokenization_lab(TokenizationLabConfig(vocab_size=900))` وقارن انخفاض `ar_fertility` وارتفاع `ar_bytes_per_token` مقارنة بالقيمة الافتراضية `640`.
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل اختبارات المحطة وتأكد من اجتياز جميع الحالات دون تحذيرات أو اتصالات شبكية.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إثبات رفع استدعاء البحث المزعج إلى `100%` عبر `SEARCH_RECALL_PROFILE` مع بقاء تصادم الأزواج الصرفية `0%` في `MORPHOLOGY_NER_PROFILE`.
- [ ] التحقق من أن `Rust ByteLevel BPE` يحقق `roundtrip_exact == True` و`0` رموز `<UNK>` على النصوص العربية والإنجليزية المختلطة.
- [ ] إكمال خلية `# TODO` في [`notebook.ipynb`](notebook.ipynb) وإزالة `NotImplementedError`.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_tokenization_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- أضف ملف تطبيع ثالث باسم `legal_search_strict` يوحّد الهمزات والأرقام ويزيل علامات `Bidi` والتطويل، لكنه يُبقي التاء المربوطة (`fold_teh_marbuta=False`)، وقس أثره على زوجي `كرة`/`كره` و`المدرسة`/`المدرسه`.

---

[العودة إلى صفحة المحطة](README.md)
