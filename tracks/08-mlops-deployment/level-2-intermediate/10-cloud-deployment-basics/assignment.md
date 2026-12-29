# الواجب العملي — أساسيات النشر السحابي والتسليم التدريجي (`Cloud Deployment & Progressive Delivery`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`)
> **الهدف:** بناء بوابة قرار كناري حقيقية تجمع بين معدل الأخطاء والحد الأعلى لفاصل ثقة ويلسون وزمن الاستجابة `p95`، والتحقق من تصريف الطلبات الجارية دون إسقاط أي طلب.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1 — تشغيل المرجع وفحص السيناريوهات الحية:**
   شغّل السكربت المرجعي وتحقق من مخرجات السيناريوهات السبعة (`Blue/Green`، **التحديث التدريجي (`Rolling Update`)**، `Shadow + Canary`، وحالات التراجع الآلي):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 examples/cloud_deploy_sim.py
   ```
2. **الخطوة 2 — إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb):**
   أكمل دالة `evaluate_canary_slo_gate(errors, total, latencies_ms, max_error_rate=0.05, max_p95_ms=15.0, min_samples=10)` بحيث:
   - ترفض الترقية تلقائياً مع السبب `"insufficient_samples"` إذا كان `total < min_samples`.
   - تحسب `error_rate = errors / total` و`wilson_upper = mod.wilson_upper_bound(errors, total)` و`p95_ms = float(np.percentile(latencies_ms, 95))`.
   - ترفض الترقية إذا تجاوز `error_rate > max_error_rate` أو `p95_ms > max_p95_ms`، وتعيد قاموس قرار واضح يحتوي على `{"promote": bool, "reason": str, "error_rate": float, "wilson_upper": float, "p95_ms": float}`.
3. **الخطوة 3 — التحقق من عزل مقاييس `Prometheus` وتصريف الطلبات:**
   شغّل بوابة اختبارات إثبات البناء وتأكد من نجاح جميع `14` اختباراً دون أخطاء أو تحذيرات:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_progressive_delivery_checkpoint.py
   ```

---

## معايير القبول والتحقق الذاتي (`Self-Check`)

- [ ] جميع نسخ `v2` غير الجاهزة تُحجب عند `/startupz` أو `/readyz` دون توجيه طلب واحد إليها (`unready_rejections == 0`).
- [ ] تصريف الطلبات الجارية يحول `/readyz` إلى `503` ويكمل جميع الطلبات المفتوحة مع `dropped_requests == 0`.
- [ ] مرحلة الإطلاق الظلي (`Shadow`) تسجل تباين التوقعات وأخطاء الظل مع `user_impacted_requests == 0`.
- [ ] خرق معدل الأخطاء أو خرق زمن `p95` يوقف الإطلاق الكناري فوراً ويعيد `100%` من الزيارات إلى النسخة المستقرة `v1`.
- [ ] اجتياز `pytest -v tests/test_progressive_delivery_checkpoint.py` بالكامل (`14 passed`).

---

<details>
<summary>تلميح مساعد (افتحه عند الحاجة فقط)</summary>

- عند اختبار عدد العينات قبل القسمة تتجنب أخطاء القسمة على صفر وتمنع ترقية نموذج على عينة صغيرة مضللة (`total < min_samples`).
- استخدم `np.percentile(latencies_ms, 95)` على قائمة الأزمان بالمللي ثانية، وقارنها مباشرةً بقيمة `max_p95_ms`.

</details>

---

[العودة إلى صفحة المحطة](README.md)
