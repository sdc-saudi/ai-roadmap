# واجب إثبات البناء — المحطة 18: تحسين التكلفة والأداء (`Cost & Performance Optimization`)

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** قياس الوفر المالي الشهري الحقيقي بالانتقال من `FP16 On-Demand` إلى `INT8 + Hybrid Spot + Prefix Caching` والتحقق من سلامة تكميم `ONNX Runtime` وحدود `VRAM` و`Roofline`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل اختبار التكميم الفعلي وبوابة الاختبارات المرجعية
1. شغّل [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) وراجع الأرقام المقاسة فعلياً: حجم ملف `FP32` مقابل `INT8`، وفارق `ROC-AUC` و`Brier Score`، ونتيجة `Roofline` لمرحلتي `Prefill` و`Decode`.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`8` اختبارات):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_cost_perf_checkpoint.py
   ```

### المهمة 2 — التحقق من أثر `Prefix Caching` وحد `VRAM`
1. قارن في `ServingOption` تكلفة المليون رمز (`cost_per_1m_tokens_usd`) وزمن `p95` عندما تتغير نسبة `prefix_cache_hit_ratio` من `0.0` إلى `0.80` عند `prompt_tokens=2048`.
2. جرّب إضافة نموذج `32B` بدقة `FP16` على بطاقة `24GB` (`NVIDIA-L4-24GB`) وتأكد من رفضه تلقائياً عبر `vram_fits=False` داخل `find_pareto_frontier()`.

### المهمة 3 — إكمال تحدي حاسبة الوفر الشهري وبوابة التكميم في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `plan_monthly_finops_migration(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تستدعي `find_pareto_frontier()` على كتالوج الخيارات المعطى مع `max_p95_ms` و`min_roc_auc`.
2. تحسب التكلفة الشهرية بالدولار لخيار الأساس (`baseline_name`) مقارنةً بأرخص خيار مؤهل على حد باريتو (`recommended_lowest_cost`) لعدد طلبات شهري `monthly_requests`.
3. تتحقق من نجاح بوابة تكميم `ONNX Runtime` (`onnx_report.quality_gate_passed`).
4. ترجع `{"approved": bool, "chosen_config": str | None, "baseline_monthly_usd": float, "optimized_monthly_usd": float, "monthly_savings_usd": float, "savings_pct": float}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] تحقيق خفض فعلي في حجم ملف `ONNX` يتجاوز `50%` مع الحفاظ على فارق `ROC-AUC <= 0.015` و`Brier <= 0.015`.
- [ ] إثبات أن مرحلة `Prefill` تقع في نطاق `compute_bound` بينما تقع `Decode` في نطاق `memory_bandwidth_bound`.
- [ ] إثبات أن خطة `Spot` الهجينة تحافظ على نفس `requests_per_second` للبطاقة وتحقق التوفير عبر التكلفة الساعية الموزونة فقط.
- [ ] استبعاد الإعدادات المخالفة لجودة `ROC-AUC` أو لسقف ذاكرة `VRAM` من حد باريتو.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_cost_perf_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- قارن التكميم إلى `QuantType.QInt8` مقابل `QuantType.QUInt8` داخل `run_onnx_quantization_benchmark()` وسجّل الفرق في الحجم وزمن `p95` و`max_abs_prob_diff`.

---

[العودة إلى صفحة المحطة 18](README.md)
