# الواجب الخفيف — `Statistical inference application` | تطبيق الاستدلال الإحصائي

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة بوابة قرار مزدوجة تتحقق من الدلالة الإحصائية (`p < 0.05`) والأهمية العملية (`ci95_lo >= min_mde`) معاً.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/inference_and_bootstrap.py`](examples/inference_and_bootstrap.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `decision_gate(z_res, min_practical_uplift_pp=0.5)` تعيد `'SHIP'` فقط إذا كان `p_value < 0.05` و`ci95_lo_pp >= min_practical_uplift_pp`.
3. **الخطوة 3:** شغّل `bootstrap_diff_ci` مع `stat_fn=statistics.mean` وقارن عرض فترة الثقة مع `welch_t_test`.
4. **الخطوة 4:** اختبر حالة بعينة كبيرة (`n=200,000`) وأثر تافه (`+0.1pp`) وتأكد أن `decision_gate` يرفض الإطلاق (`HOLD_LOW_IMPACT`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض التجربة ذات الأثر الضئيل حتى لو كانت `p < 0.01`.
- [ ] تقارب حدود `Bootstrap Mean CI` مع حدود `Welch` عند `n=250`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/inference_and_bootstrap.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. `if z_res["p_value"] < 0.05 and z_res["ci95_lo_pp"] >= min_practical_uplift_pp: return "SHIP"`.
2. تذكّر أن تمرير `stat_fn=statistics.mean` يعمل مباشرة مع `bootstrap_diff_ci` دون أي تعديل عليها.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
