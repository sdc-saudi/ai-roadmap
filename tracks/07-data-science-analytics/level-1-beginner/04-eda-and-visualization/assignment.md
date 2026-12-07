# الواجب الخفيف — `EDA and visualization` | التحليل الاستكشافي وتصوير البيانات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** بناء مصفوفة الارتباط (`3×3`) بين `study_hours_wk` و`sessions_wk` و`completion_pct` وعرض مدرّج تكراري لنسبة الإتمام.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/eda_unicode_charts.py`](examples/eda_unicode_charts.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `correlation_matrix(records)` تعيد قاموساً متداخلاً لمعامل `Pearson r` بين الأعمدة العددية الثلاثة.
3. **الخطوة 3:** استخدم `render_histogram` لرسم توزيع `completion_pct` باستخدام `5` فئات (`bins=5`).
4. **الخطوة 4:** أضف سطراً يطبع المدينة الأعلى في متوسط `study_hours_wk` ويتحقق من تطابقها مع أعلى نسبة إتمام.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] القطر الرئيسي في مصفوفة الارتباط يساوي `1.0` دائماً وتناظر العناصر (`r(x,y) == r(y,x)`).
- [ ] ظهور جميع الفئات في المدرّج التكراري بمجموع يساوي `120` متعلماً.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/eda_unicode_charts.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. مرّر القائمة `comp = [r.completion_pct for r in data]` إلى `render_histogram`.
2. للتحقق من التناظر: `assert pearson_corr(a, b) == pearson_corr(b, a)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
