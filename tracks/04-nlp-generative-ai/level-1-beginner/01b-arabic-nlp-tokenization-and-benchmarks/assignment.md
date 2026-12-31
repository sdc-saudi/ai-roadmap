# الواجب التطبيقي — المحطة 01b: `Arabic NLP, Dialectal Tokenization & Benchmarks`

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)
> **الهدف:** قياس ضريبة التقطيع العربي عبر الفصحى واللهجات والتبديل اللغوي، وحساب انكماش نافذة السياق ومضاعف التكلفة، والتحقق من اجتياز بوابة `pytest`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل مختبر ضريبة التقطيع اللهجي:**
   شغّل [`examples/arabic_dialect_fertility_lab.py`](examples/arabic_dialect_fertility_lab.py) وراجع جدول `Fertility` و`Parity Ratio` و`effective_words_in_8k` عبر التنويعات الست (`English` و`MSA` و`Saudi/Gulf` و`Egyptian` و`Levantine` و`Code-Switching`).
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `compute_arabic_context_and_cost_budget()` لحساب عدد الكلمات التي تستوعبها نافذة سياق طولها `L` وتكلفة معالجة مليون كلمة عربية مقارنة بالإنجليزية.
3. **الخطوة 3 — إضافة 3 جمل جديدة من مجال عملك:**
   أضف 3 جمل متوازية (إنجليزية وفصحى ولهجة خليجية وتبديل لغوي) من مجال عملك التقني أو التجاري، وقس نسبة التوفير في الرموز بين `cl100k_base` و`o200k_base` والمقطّع العربي المكيّف.
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل اختبارات المحطة وتأكد من اجتياز جميع الحالات دون أخطاء.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] التحقق بالأرقام من أن `o200k_base` يخفض رموز العربية بأكثر من `35%` مقابل `cl100k_base`، وأن المقطّع العربي المكيّف يخفضها بأكثر من `50%`.
- [ ] تتبّع انكماش نافذة `8,192` رمزاً من نحو `8,000` كلمة إنجليزية إلى قرابة `2,050` كلمة لهجية على `cl100k_base`.
- [ ] إكمال خلية `# TODO` في [`notebook.ipynb`](notebook.ipynb) وإزالة `NotImplementedError`.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_arabic_nlp_fertility_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- شغّل مقتطف `inspect_hf_tokenizer_online_snippet()` داخل `Google Colab` (مع تفعيل الإنترنت) وقارن `Fertility` مقطّع `ALLaM` أو `Qwen2.5` على جمل `PARALLEL_CORPUS` مباشرةً.

---

[العودة إلى صفحة المحطة](README.md)
