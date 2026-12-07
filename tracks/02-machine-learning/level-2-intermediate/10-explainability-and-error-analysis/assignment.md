# الواجب الخفيف — `Explainability and error analysis` | قابلية التفسير وتحليل الأخطاء

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** بناء نسخة محسّنة من السكربت تُدخل مؤشر الشريحة `is_startup_high_util` لخفض `FN Rate` لشريحة `new_startup`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/explainability_error_analysis.py`](examples/explainability_error_analysis.py) وسجّل `fn_rate` لشريحة `new_startup`.
2. **الخطوة 2:** أضف عموداً خامساً `startup_high_util` (`1.0` إذا كانت الشريحة `new_startup` و`util > 0.2` وإلا `0.0`) مع وزن مناسب `w5=1.6`.
3. **الخطوة 3:** أعد تشغيل `slice_error_report` وتحقق من انخفاض `fn_rate` لشريحة `new_startup` مع بقاء دقة الشرائح الأخرى ثابتة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] انخفاض واضح في `fn_rate` لشريحة `new_startup` مقارنة بالنسخة الأولية.
- [ ] ظهور الميزة الجديدة ضمن أعلى الخصائص في `permutation_importance`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/explainability_error_analysis.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. عند بناء `X` في `main()` أضف القيمة `1.0 if (seg == 'new_startup' and util > 0.2) else 0.0` في نهاية كل صف، وزد قائمة الأوزان والأسماء.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
