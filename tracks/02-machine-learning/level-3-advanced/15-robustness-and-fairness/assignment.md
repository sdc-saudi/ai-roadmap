# الواجب الخفيف — `Robustness and fairness` | المتانة والعدالة في النماذج

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة مسح لمستويات الضوضاء (`0.05` إلى `0.30`) وحساب فرق الدقة الكلية قبل وبعد تعديل العتبات.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/robustness_and_fairness.py`](examples/robustness_and_fairness.py) وسجّل الفجوات قبل التخفيف وبعده.
2. **الخطوة 2:** احسب الدقة الكلية (`overall accuracy`) للنظام قبل تطبيق `eq_thresholds` وبعده، ولاحظ حجم التنازل المطلوب إن وُجد.
3. **الخطوة 3:** استدعِ `perturbation_flip_rate` عند ثلاث قيم للضوضاء `noise_std in [0.05, 0.15, 0.30]` واطبع الجدول.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ارتفاع `flip_rate` بشكل مطرد مع زيادة `noise_std`.
- [ ] بقاء `equal_opportunity_tpr_diff < 0.06` بعد تطبيق `eq_thresholds`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/robustness_and_fairness.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `sum(1 for yt, pr in zip(y, preds) if yt == pr) / len(y)` لحساب الدقة الكلية في الحالتين.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
