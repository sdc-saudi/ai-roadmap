# واجب إثبات البناء — المحطة 15a: محركات استدلال النماذج اللغوية وتقديمها (`vLLM` و`SGLang`)

> **المدة المقترحة:** 35–40 دقيقة · **المستوى:** المتقدم (`Advanced`)
> **الهدف:** بناء مستشار تخطيط سعة استدلال `LLM` يجمع معادلة `VRAM/KV-Cache`، ومقياس تقليص التجزئة في `PagedAttention`، وتقييم `Speculative Decoding` و`PD Disaggregation` لتحديد التكوين الأمثل لبطاقات `GPU`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/llm_inference_engine.py`](examples/llm_inference_engine.py) وراجع مخرجات `PagedKVCacheAllocator` و`benchmark_schedulers` و`plan_kv_cache_capacity` ومقياس البث التدفقي `SSE`.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`12` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llm_inference_checkpoint.py
   ```

### المهمة 2 — التحقق التجريبي من أثر `GQA` و`FP8` وإبطال البادئة المشتركة
1. قارن `plan_kv_cache_capacity()` لنموذج `Qwen2.5-32B-GQA` على `L4-24GB` بين `bf16` (غير قابل للتحميل) و`int4 + fp8 KV` (قابل للتشغيل مع دفعات متزامنة).
2. اختبر في `PagedKVCacheAllocator` أثر تغيير رمز واحد في أول كتلة من `System Prompt` مقابل تغييره في الكتلة الأخيرة؛ وتأكد أن تعديل البداية يبطل مشاركة جميع الكتل اللاحقة بسبب التجزئة المتسلسلة (`Chain Hashing`).

### المهمة 3 — إكمال تحدي مستشار تخطيط السعة في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `recommend_gpu_serving_plan(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تفحص قائمة تكوينات `(gpu_name, weight_dtype, kv_dtype)` عبر `plan_kv_cache_capacity()`.
2. تستبعد أي تكوين لا يحقق `fits_on_single_gpu=True` أو يقل فيه `max_concurrent_batch_size` عن `target_concurrency`.
3. تختار التكوين الأقل تكلفة (`L4-24GB < A100-80GB < H100-80GB`) وتدمج توصية `evaluate_pd_disaggregation()`.
4. ترجع `{"feasible": bool, "selected_gpu": str | None, "weight_dtype": str | None, "kv_dtype": str | None, "max_batch": int, "pd_strategy": str}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] إثبات مشاركة الكتل الفيزيائية بالمعرّف نفسه (`ref_count >= 2`) بين الطلبات ذات `System Prompt` المشترك وتقليص التجزئة الداخلية بنسبة تتجاوز `90%`.
- [ ] التحقق من تفوق `Continuous Batching` على `Static Batching` في الاستغلال وزمن `TTFT`.
- [ ] تطابق حساب `compute_kv_cache_bytes()` تماماً مع معادلة $M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot S \cdot B \cdot b$.
- [ ] قياس `TTFT` و`ITL` بدقة عبر `StreamingASGITransport` دون أي `time.sleep` أو `asyncio.sleep` مقيدة بالزمن الحقيقي.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llm_inference_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف في `PagedKVCacheAllocator` سياسة إخلاء `LRU` حقيقية (تتبع آخر خطوة وصول لكل كتلة مخزنة مؤقتاً) بدلاً من الإخلاء التسلسلي، وتأكد عبر اختبار وحدة أن الكتلة الأقدم استخداماً هي التي تُخلى أولاً عند امتلاء الذاكرة.

---

[العودة إلى صفحة المحطة 15a](README.md)
