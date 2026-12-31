# الواجب التطبيقي — المحطة 04: `Language Models Basics`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`)
> **الهدف:** التحقق من محاذاة خسارة الإزاحة السببية وتطابق `KV-Cache` في `Qwen2ForCausalLM`، وإثبات عدالة `BPB` مقابل `Perplexity` عبر مقطّعي `BPE`، وتنفيذ قصّ `Min-p` مع عقوبة التكرار.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل مختبر النموذج اللغوي السببي:**
   شغّل [`examples/ngram_lm_sampling.py`](examples/ngram_lm_sampling.py) وراجع هبوط خسارة `Qwen2ForCausalLM`، وتطابق `shift_loss_abs_diff < 1e-5` و`kv_cache_max_abs_diff < 1e-5`، وفجوة `Perplexity` الاصطناعية بين `vocab=160` و`vocab=420` مقابل عدالة `BPB`.
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `min_p_and_bpb_challenge()` لحساب توزيع `Min-p` المعاد تطبيعه من `logits` مع درجة حرارة $T$، وحساب `Bits-Per-Byte (BPB)` لنص ثنائي اللغة.
3. **الخطوة 3 — اختبار تطبيع الطول في `Beam Search`:**
   جرّب تشغيل `beam_search_decode()` بقيمتي `length_alpha=0.0` و`length_alpha=0.9` وراقب أثر معامل الطول على اختيار التسلسل الأطول والأكثر اكتمالاً.
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل اختبارات المحطة وتأكد من اجتياز جميع الحالات بحتمية كاملة على `CPU`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] التحقق من تطابق خسارة الإزاحة اليدوية مع خسارة `Qwen2ForCausalLM` وتطابق التوليد عبر `KV-Cache` (`max_abs_diff < 1e-5`).
- [ ] إثبات أن تساوي الخسارة الكلية (`NLL`) بين مقطّعي `160` و`420` يعطي قيم `Perplexity` متباعدة بأكثر من `1.5x` بينما يظل `BPB` متطابقاً تماماً.
- [ ] إثبات أن `Min-p` يقصّ ذيل الضوضاء بأحكام أعلى من `Top-p` عند الثقة العالية (`T=1.4`) ويوسّع المرشحين تلقائياً عند التردد، وأن عقوبة التكرار تخفض احتمال الرمز المكرر.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_causal_lm_decoding_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- نفّذ **تجميع التسلسلات المتراصة (`Sequence Packing`)** عبر دمج جميع جمل التدريب مفصولةً برمز `<eos>` في مصفوفة ثابتة الطول، ثم قارن زمن التدريب وهدر الرموز (`0%` مقابل `padded_waste_ratio`).

---

[العودة إلى صفحة المحطة](README.md)
