# الواجب الخفيف — `Time series analysis` | تحليل السلاسل الزمنية

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** توسيع `rolling_origin_backtest` لإضافة مقياس `RMSE` ومقارنة أداء نموذج متوسط آخر 4 أسابيع (`Moving Average 4w`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/time_series_decomposition.py`](examples/time_series_decomposition.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف حساب `rmse` (`math.sqrt(mean(e**2))`) لكل نموذج داخل `rolling_origin_backtest`.
3. **الخطوة 3:** أضف نموذجاً ثالثاً `moving_avg_4w` يتنبأ بمتوسط آخر 4 أسابيع في `train` وقارن `MAE` و`MAPE` و`RMSE`.
4. **الخطوة 4:** تحقق من عدم وجود أي استخدام لعناصر `values[h:]` داخل حلقة التنبؤ.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق `RMSE >= MAE` دائماً في نتائج النماذج الثلاثة.
- [ ] استمرار تفوق `double_exp_smoothing` على `seasonal_naive` في `MAPE`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/time_series_decomposition.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. احفظ الأخطاء المربعة `sq_err = (actual - pred) ** 2` ثم احسب `round(math.sqrt(statistics.mean(sq_errs)), 2)`.
2. نموذج 4 أسابيع: `pred_ma4 = statistics.mean(train[-4:])`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
