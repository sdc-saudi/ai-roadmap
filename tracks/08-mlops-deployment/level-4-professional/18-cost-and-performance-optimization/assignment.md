# الواجب الخفيف — `Cost and performance optimization` | تحسين التكلفة والأداء

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** حساب التوفير الشهري المتوقع عند خدمة `200` مليون تنبؤ شهرياً وإضافة مرشّح ذاكرة معالج الرسوميات (`GPU VRAM Limit`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) وسجّل فرق `$/1M` بين `GPU-FP16-OnDemand-b1` و`GPU-INT8-Spot-b8`.
2. **الخطوة 2:** أضف حقلاً جديداً `vram_gb: float` إلى `ServingProfile` (مثلاً `16.0` لصيغة `FP16` و`8.5` لصيغة `INT8`) وأضف قيد `max_vram_gb: float = 12.0` داخل `find_pareto_frontier` لاستبعاد النماذج التي تتطلب بطاقة أكبر.
3. **الخطوة 3:** أنشئ دالة `monthly_savings_usd(baseline_profile, chosen_profile, monthly_predictions=200_000_000)` لحساب الوفر الشهري بالدولار ونسبة الخفض المئوية.
4. **الخطوة 4:** اختبر الدالة على التحول من `GPU-FP16-OnDemand-b1` إلى `GPU-INT8-Spot-b8`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استبعاد الإعدادات المتجاوزة لسقف ذاكرة البطاقة `max_vram_gb=12.0`.
- [ ] حساب نسبة توفير واضحة تتجاوز `85%` في الفاتورة الشهرية مع استيفاء هدف مستوى الخدمة (`SLO`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/finops_inference_optimizer.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف مزيج نشر هجين (`70% Spot + 30% On-Demand`) واحسب تكلفته الموزونة بدلاً من الاعتماد الكامل على `Spot`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. الوفر الشهري: `(baseline.cost_per_1m_predictions - chosen.cost_per_1m_predictions) * (monthly_predictions / 1_000_000.0)`.
2. يتضاعف استيعاب بطاقة `12GB` بسهولة عند التكميم إلى `INT8`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
