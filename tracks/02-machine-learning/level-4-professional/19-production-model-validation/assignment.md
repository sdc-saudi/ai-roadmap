# الواجب الخفيف — `Production model validation` | التحقق من النماذج في بيئة الإنتاج

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** اختبار رفض البوابة لسبب خرق زمن الاستجابة (`p95 > 20ms`) وحساب `PSI` على مخرجات الاحتمالات.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/production_validation_drift.py`](examples/production_validation_drift.py) ولاحظ قيم `PSI` و`KS`.
2. **الخطوة 2:** استدعِ `shadow_promotion_gate` بسيناريو ثالث يحقق جودة ممتازة (`chall_acc=0.89`) و`max_psi=0.05` لكن ببطء `chall_p95_ms=28.5`.
3. **الخطوة 3:** احسب أيضاً `population_stability_index` على قائمتي احتمالات متوقعة (مرجعية مقابل متضخمة) للتدرب على رصد `Prediction Drift`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ترفض البوابة الترقية بسبب `Latency SLO breach` رغم تفوق الدقة.
- [ ] التقاط ارتفاع `PSI` في الاحتمالات عند انحراف مخرجات النموذج.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/production_validation_drift.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من `assert dec_slow == "REJECT" and "Latency" in " ".join(reasons_slow)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
