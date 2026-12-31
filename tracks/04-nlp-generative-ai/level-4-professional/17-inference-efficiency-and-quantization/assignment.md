# الواجب التطبيقي — `Speculative Decoding, AWQ Quantization & KV-Cache Roofline`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** اختبار حساسية فك الترميز التخميني لطول التنبؤ $\gamma$ وجودة النموذج المسوّدة (`Draft Model`)، وقياس تفوّق تحجيم القنوات البارزة (`AWQ`) على التكميم الساذج عند وجود قيم شاذة في التفعيلات.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/kv_cache_and_quantization.py`](examples/kv_cache_and_quantization.py) وتحقّق من تطابق التوليد الجشع (`ExactGreedy=True`) حرفياً بين فك الترميز التخميني والنموذج الهدف مع تقليص تمريرات النموذج الهدف، وتحقق من تقارب التوزيع الاحتمالي (`Stochastic TVD < 0.12`).
2. **الخطوة 2:** قارن في `benchmark_qwen2_quantization` بين `group_size=8` و`group_size=32` على أوزان `Qwen2ForCausalLM`، وسجّل أثر ذلك على `compression_vs_fp32` و`activation_output_mse` لكل من `Naive INT4` و`AWQ INT4`.
3. **الخطوة 3:** احسب باستخدام `calculate_kv_cache_gib` و`calculate_mla_kv_cache_gib` أقصى حجم دفعة متزامن (`batch_size`) يمكن تشغيله على بطاقة `GPU` بذاكرة `80 GiB` (مع حجز `16 GiB` للأوزان) لطول سياق `S = 32768` لكل من `GQA-8 FP16` و`MLA FP16`.
4. **الخطوة 4:** أكمل خلية التحدي (`# TODO`) في [`notebook.ipynb`](notebook.ipynb) لحساب نقطة التقاطع التي تتفوّق فيها كلفة تشغيل النموذج المسوّدة على العائد من التمريرات المقبولة في فك الترميز التخميني (`Effective Wall-Clock Speedup`)، ثم شغّل بوابة `pytest`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] إثبات التطابق الجشع الكامل (`greedy_exact_match_all_prompts == True`) وتسريع تمريرات الهدف `>= 1.5x` وتقارب التوزيع العشوائي (`TVD < 0.12`).
- [ ] تفوّق `AWQ INT4 (Salient)` على `Naive INT4 (Group)` بخفض `activation_output_mse` ورفع `logit_cosine_sim` على أوزان `Qwen2ForCausalLM` الحقيقية.
- [ ] انخفاض هدر الذاكرة من `> 50%` في التخصيص المتجاور إلى `< 5%` في `PagedAttention`.
- [ ] نجاح السكربت وبوابة الاختبارات محلياً دون اتصال أو تحذيرات:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/kv_cache_and_quantization.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_inference_quant_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- جرّب تكميم `Qwen2.5-3B-Instruct` عبر `torchao.quantization.int4_weight_only` أو `vLLM` مع `--quantization awq` و`--speculative-model` على `Colab T4 GPU` وقِس `TTFT` و`Decode tok/s` الفعلية مقارنةً مع `FP16`.

---

[العودة إلى صفحة المحطة](README.md)
