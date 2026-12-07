# الواجب الخفيف — `Advanced SQL and data modeling` | SQL المتقدمة ونمذجة البيانات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** كتابة استعلام SQL بدالة نافذة يحسب حصة كل فئة من إجمالي الإيراد (`SUM(...) OVER ()`) والمتوسط المتحرك لآخر طلبين لكل شهر.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/star_schema_window_queries.py`](examples/star_schema_window_queries.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف استعلاماً في `run_advanced_window_queries` يحسب `share_of_total_pct` لكل منتج باستخدام `ROUND(total_rev_sar * 100.0 / SUM(total_rev_sar) OVER (), 2)`.
3. **الخطوة 3:** أضف إلى `monthly_mom` عموداً يحسب المتوسط المتحرك لآخر شهرين عبر `AVG(month_rev_sar) OVER (ORDER BY year_month ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)`.
4. **الخطوة 4:** تحقق من أن مجموع `share_of_total_pct` يساوي `100.0%` تقريباً (ضمن `0.1`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] حساب `share_of_total_pct` دون أي استعلام فرعي منفصل للإجمالي.
- [ ] مطابقة إجمالي إيرادات الأشهر الثلاثة (`1700 + 2500 + 3950 = 8150.0`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/star_schema_window_queries.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تذكّر أن `SUM(col) OVER ()` بدون `PARTITION BY` يحسب المجموع العام للجدول كله.
2. في `monthly_mom` تكون قيمة `prev_month_sar` للشهر الأول `None` دائماً وهو سلوك سليم لدالة `LAG`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
