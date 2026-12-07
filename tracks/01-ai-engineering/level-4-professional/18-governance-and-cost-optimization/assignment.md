# الواجب الخفيف — `Governance and cost optimization` | الحوكمة وتحسين التكلفة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** حساب أثر رافعات خفض التكلفة وتوثيق توصية الحوكمة في ورقة العمل [`worksheet.md`](worksheet.md).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/finops_cost_model.py`](examples/finops_cost_model.py) وسجّل التكلفة الأساسية والمحسّنة داخل [`worksheet.md`](worksheet.md).
2. **الخطوة 2:** اختبر سيناريو توسع حجم الطلبات إلى `250,000` طلب شهرياً واحسب الفاتورة في الحالتين (`Baseline` مقابل `Optimized`).
3. **الخطوة 3:** أضف دالة فحص ميزانية `check_spend_cap(current_spend, monthly_budget)` تعيد `"OK"` إذا كان الإنفاق `< 75%`، و`"WARNING"` بين `75%–100%`، و`"CAP_TRIGGERED"` إذا تجاوز `100%`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استكمال جميع الخانات التحليلية في [`worksheet.md`](worksheet.md) بأرقام دقيقة.
- [ ] التحقق من حالات الحدود (`74.9%`، و`75.0%`، و`100.0%`) في دالة `check_spend_cap`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/finops_cost_model.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من الحدود بصورة تنازلية:
   ```python
   ratio = current_spend / monthly_budget
   if ratio >= 1.0:
       return "CAP_TRIGGERED"
   if ratio >= 0.75:
       return "WARNING"
   return "OK"
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
