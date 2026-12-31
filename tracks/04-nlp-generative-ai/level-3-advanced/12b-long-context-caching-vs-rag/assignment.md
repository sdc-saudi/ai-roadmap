# الواجب التطبيقي — `Long-Context Internals: RoPE/YaRN, ColBERT MaxSim & KV Cache vs. RAG`

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** تحليل حساسية نطاقات تردد `YaRN` وتصميم دالة قرار آلية (`select_context_architecture`) توازن بين `KV Prefix-Cache` و`Hybrid RAG + ColBERT` بناءً على حجم الوثائق ومعدل التحديث وكمون `TTFT`.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/long_context_rope_colbert_lab.py`](examples/long_context_rope_colbert_lab.py) وافحص جدول استراتيجيات `RoPE` ومنحنى `NIAH` وتفوّق `ColBERT MaxSim` ونقطة تعادل التكلفة (`breakeven_corpus_tokens`).
2. **الخطوة 2:** اختبر رفع عامل التوسّع في `LongContextLabConfig` إلى `16x` (`extended_context_len=32_768`) وقارن كيف يتغير معامل حرارة الانتباه `attn_temperature_scale` في `YaRN` وانحراف الانتروبيا مقارنة باستراتيجية `PI`.
3. **الخطوة 3:** جرّب تغيير معدل تحديث الوثائق (`doc_updates_per_hour`) في `CacheVsRagScenario` من `0.5` إلى `15.0` مع `cache_ttl_minutes=5.0`، واحسب كيف تتحرك نقطة التعادل الاقتصادية لصالح `Hybrid RAG`.
4. **الخطوة 4:** أضف استعلاماً عربياً متعدد القفزات وفقرة جديدة في `evaluate_colbert_vs_dense_multihop` وتأكد من نجاح حزمة `tests/test_long_context_checkpoint.py`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] إثبات أن `YaRN` يحافظ على الدقة الموضعية القريبة (`local_delta1_cosine`) أفضل من `PI` ويضبط حرارة الانتباه بدقة $\sqrt{1/t} = 0.1\ln(s)+1$.
- [ ] نجاح التمرير الأمامي لنموذج `Qwen2ForCausalLM` مع `rope_scaling={"rope_type": "yarn"}` بطول يتجاوز `original_max_position_embeddings`.
- [ ] تفوّق `ColBERT MaxSim` على التضمين الكثيف أحادي المتجه في `MRR` و`Recall@1` على الاستعلامات العربية متعددة القفزات.
- [ ] تحديد نقطة تعادل `KV Prefix-Cache` مقابل `Hybrid RAG` والتحقق من نجاح التشغيل والاختبارات محلياً:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/long_context_rope_colbert_lab.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_long_context_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- نفّذ ضغطاً ثنائي البت (`1-bit / 2-bit sign quantization`) لمتجهات رموز `ColBERT` وقِس نسبة التوفير في الذاكرة مقابل التغير في `MRR`.

---

[العودة إلى صفحة المحطة](README.md)
