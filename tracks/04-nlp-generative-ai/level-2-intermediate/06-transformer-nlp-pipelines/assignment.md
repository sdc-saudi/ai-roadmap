# الواجب التطبيقي — المحطة 06: `Transformer NLP Pipelines`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`)
> **الهدف:** إثبات ثبات قناع الحشو (`Padding Mask`) في المُشفّر ثنائي الاتجاه، وتنفيذ قناع النطاقات المستحيلة لاستخراج إجابات `QA` الدقيقة عبر `offset_mapping`، وقياس أثر التجميع الديناميكي المرتّب بالطول على هدر الحشو وعمليات الانتباه.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل مختبر خطوط المُشفّرات المحلي:**
   شغّل [`examples/transformer_pipeline_sim.py`](examples/transformer_pipeline_sim.py) وراجع خسارة `MLM`، ودلتا السياق الأيمن (`bidirectional_right_context_delta > 0`)، وثبات `masked_mean_pool` أمام رموز `[PAD]`، وفشل فكّ `QA` غير المقنّع مقابل نجاح الفكّ المقنّع بالعربية والإنجليزية.
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `masked_qa_and_pad_ratio_challenge()` لبناء مصفوفة $S[s,e]$ المقنّعة بالقيمة $-\infty$ (مع فرض $s \le e$ وحدّ `max_answer_len` وقناع السياق)، وحساب نسبة هدر الحشو $\rho_{\text{pad}}$ لدفعة أطوال متغيرة.
3. **الخطوة 3 — تجربة أحجام دفعات مختلفة في `Dynamic Bucketing`:**
   جرّب تشغيل `benchmark_dynamic_bucketing()` بقيم `batch_size=2` و`batch_size=8` وقارن `bucketed_pad_ratio` و`flops_reduction_pct`، وتحقّق من بقاء `output_max_abs_diff < 1e-4`.
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل بوابة اختبارات المحطة وتأكد من اجتياز جميع الحالات بحتمية كاملة بلا شبكة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إثبات أن تغيير رمز يقع يمين `[MASK]` يغيّر تمثيل `[MASK]` في `BertForMaskedLM` (انتباه ثنائي الاتجاه حقيقي).
- [ ] التحقق من أن `padding_mask_invariance_diff < 1e-5` مع وجود قناع الحشو (`Padding Mask`) مقابل انحراف واضح عند إهماله.
- [ ] التحقق من أن جميع عناصر المثلث السفلي ($e < s$) ومواضع السؤال في مصفوفة `QA` تساوي $-\infty$، وأن النص المستخرج يطابق الإجابة الحرفية العربية والإنجليزية.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_transformer_pipelines_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- أضف استعلاماً عربياً ثالثاً مع فقرة طويلة وتحقّق من أثر تقليص `max_answer_len` من `8` إلى `2` على النطاق المستخرج في `decode_qa_span()`.

---

[العودة إلى صفحة المحطة](README.md)
