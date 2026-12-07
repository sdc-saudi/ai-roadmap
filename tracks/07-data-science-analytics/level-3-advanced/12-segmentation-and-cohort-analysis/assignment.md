# الواجب الخفيف — `Segmentation and cohort analysis` | التجزئة وتحليل المجموعات (Cohort Analysis)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** بناء مصفوفة **إيراد المجموعات (`Cohort Net Revenue`)** وإضافة متوسط `ARPU` لكل شريحة في تقرير `RFM`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/rfm_and_cohort_retention.py`](examples/rfm_and_cohort_retention.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `build_cohort_revenue_matrix(events)` تعيد إجمالي الإنفاق بالريال لكل `(cohort, offset)` بدلاً من النسبة المئوية.
3. **الخطوة 3:** أضف الحقل `avg_ltv_sar` (`total_ltv_sar / customers`) لكل شريحة في مخرجات `score_rfm_segments()`.
4. **الخطوة 4:** تحقق من أن `avg_ltv_sar` لشريحة `Champions` أعلى من `Hibernating`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق مجموع العملاء في شرائح `RFM` مع `240` عميلاً.
- [ ] تفوق متوسط إنفاق `Champions` على جميع الشرائح الأخرى.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/rfm_and_cohort_retention.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. احسب `cohort_rev[(cohort, off)] += ev.amount_sar` في حلقة على `events`.
2. أضف `s["avg_ltv_sar"] = round(s["total_ltv_sar"] / s["customers"], 2)` بعد الانتهاء من تجميع الشرائح.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
