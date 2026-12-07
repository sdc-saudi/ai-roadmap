# الواجب الخفيف — `Metrics governance` | حوكمة مؤشرات الأداء

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إكمال ورقة العمل [`worksheet.md`](worksheet.md) وإضافة تدقيق مؤشر ثانٍ (`Logo Churn Rate`) داخل `metrics_governance_auditor.py`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح ورقة العمل [`worksheet.md`](worksheet.md) وشغّل السكربت [`examples/metrics_governance_auditor.py`](examples/metrics_governance_auditor.py) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** استكمل جميع الخانات الفارغة في [`worksheet.md`](worksheet.md) بناءً على مخرجات تشغيل `metrics_governance_auditor.py`.
3. **الخطوة 3:** أضف في `examples/metrics_governance_auditor.py` دالة تدقيق لمؤشر `Logo Churn Rate` تقارن تعريفين: أحدهما يشمل الحسابات التجريبية في المقام والآخر يقتصر على المدفوعة فقط.
4. **الخطوة 4:** تحقق عبر `assert` من رفض التعريف الذي يخلط الحسابات التجريبية مع المدفوعة في المقام.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اكتمال جدول التحليل في [`worksheet.md`](worksheet.md) بالأرقام الصحيحة (`340,000` ريال).
- [ ] اكتشاف انحراف مؤشر `Logo Churn` برمجياً عند خلط الحسابات التجريبية.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/metrics_governance_auditor.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكن إعادة استخدام `CanonicalMetricSpec` وإضافة `includes_trials: bool = False` أو استثمار `audit_metric_conflicts` مباشرة.
2. تذكر: إدخال التجريبيين في مقام معدل التسرّب (`Churn`) يغيّر المقام بالكامل ويشوّه مقارنة الأشهر.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
