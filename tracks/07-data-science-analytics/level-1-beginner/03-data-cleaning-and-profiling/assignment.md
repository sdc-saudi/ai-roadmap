# الواجب الخفيف — `Data cleaning and profiling` | تنظيف البيانات وتوصيفها

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** توسيع `clean_and_flag` لرفض التواريخ المستقبلية وإنتاج ملخص إيراد يقارن الإجمالي مع وبدون القيم الشاذة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/data_cleaner_profiler.py`](examples/data_cleaner_profiler.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف معامل `cutoff_date: str = '2025-02-28'` إلى `clean_and_flag` بحيث تُنقل أي طلبات بعد هذا التاريخ إلى `quarantine` بسبب `future_date`.
3. **الخطوة 3:** أضف دالة `summarize_clean_revenue(orders)` تعيد إجمالي الإيراد شاملاً الشاذ (`total_with_outliers`) والإيراد بعد استبعاده (`total_without_outliers`).
4. **الخطوة 4:** اختبر الكود بإضافة صف اختباري بتاريخ `2026-01-01` وتأكد من دخوله إلى `quarantine`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] بقاء السجلات السليمة `6` سجلات وعزل السجل المستقبلي داخل `quarantine`.
- [ ] فرق الإيراد بين الإجمالي وبدون القيم الشاذة يساوي `9800.0`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/data_cleaner_profiler.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. بما أن التواريخ مُنسقة بصيغة `YYYY-MM-DD` فيكفي مقارنتها نصياً: `if iso_date > cutoff_date:`.
2. استخدم `sum(o.amount_sar for o in orders if not o.is_outlier)` للمجموع بدون الشواذ.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
