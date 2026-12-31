# الواجب التطبيقي — المحطة 08: `LLM APIs & Constrained Decoding`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`)
> **الهدف:** بناء `transformers.LogitsProcessor` لآلة حالة محدودة (`FSM`) فوق `Qwen2ForCausalLM` مع `KV-Cache` و`Pydantic v2 (extra="forbid")`، وقياس تسريع قناع البتات المجمّع مسبقاً مقابل المسح النمطي في كل خطوة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 — تشغيل مختبر فكّ التشفير المقيّد المحلي:**
   شغّل [`examples/structured_llm_adapter.py`](examples/structured_llm_adapter.py) وقارن نسبة الامتثال بين التوليد الحر (`0%`) والتوليد المقيّد عبر `FSM` (`100%`) في وضعي `Greedy` و`Min-p`، وتحقّق من تطابق `KV-Cache` (`max_abs_diff < 1e-4`).
2. **الخطوة 2 — إكمال تحدي المتعلّم في الدفتر (`# TODO`):**
   افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `apply_fsm_mask_and_validate_challenge()` لضبط قيم `logits` المحظورة إلى $-\infty$ وحساب التوزيع المعاد تطبيعه $p_{\text{FSM}}(v \mid s)$، ثم التحقق من أن كتلة الرموز المحظورة تساوي `0.0` بالضبط ومن قبول الكائن الصالح عبر `EnterpriseTicketExtraction`.
3. **الخطوة 3 — اختبار صرامة `extra="forbid"` في `Pydantic v2`:**
   أضف مفتاحاً إضافياً غير معرّف في المخطط (مثل `"source": "manual"`) إلى مخرج `JSON` صالح، وتحقّق من رفضه تلقائياً عبر `ValidationError`.
4. **الخطوة 4 — التحقق الآلي (`Proof-of-Build`):**
   شغّل بوابة اختبارات المحطة وتأكد من اجتياز جميع الحالات بحتمية كاملة بلا شبكة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] بلوغ معدل الامتثال لعقد `JSON + Pydantic v2 (extra="forbid")` نسبة `100%` مع `FSMConstrainedLogitsProcessor` في وضعي `Greedy` و`Min-p`.
- [ ] التحقق من هبوط كتلة الاحتمال للرموز المحظورة إلى `0.0` بالضبط مع بقاء مجموع احتمالات الرموز المسموحة مساوياً `1.0`.
- [ ] إثبات تفوق قناع البتات المجمّع مسبقاً على المسح النمطي بأكثر من `5x` عند `|V| = 2048`.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_constrained_decoding_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

- وسّع `EnterpriseJSONSchemaFSM` و`EnterpriseTicketExtraction` بإضافة حقل `"reasoning"` كأول مفتاح في كائن `JSON` قبل `"intent"` لتطبيق نمط التفكير قبل القرار (`Reasoning Before JSON`)، وتحقّق من استمرار الامتثال بنسبة `100%`.

---

[العودة إلى صفحة المحطة](README.md)
