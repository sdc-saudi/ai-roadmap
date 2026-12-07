# الواجب الخفيف — `Tree ensembles and boosting` | نماذج الأشجار والتعزيز (Boosting)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** مقارنة دقة الاختبار في `GradientBoostingClassifier` عند تغيير `lr` بين `0.05` و`0.25` و`0.8`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/tree_ensembles_boosting.py`](examples/tree_ensembles_boosting.py) ولاحظ نتائج النماذج الثلاثة.
2. **الخطوة 2:** نفّذ حلقة اختبارية على `GradientBoostingClassifier` بثلاث قيم لمعدل التعلم `lr in [0.05, 0.25, 0.8]` مع `n_estimators=40`.
3. **الخطوة 3:** قارن أيضاً بين شجرة بعمق `max_depth=1` مقابل `max_depth=3` داخل الغابة العشوائية.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يحقق `lr=0.25` توازناً أفضل من القيمة المتطرفة `0.05` (بطء التعلم) أو `0.8`.
- [ ] تجتاز جميع الفحوصات في السكربت بنجاح.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/tree_ensembles_boosting.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. انسخ دالة `accuracy(y_te, gb.predict_proba(X_te))` داخل حلقة معامل التعلّم `lr` لطباعة جدول مقارنة سريع.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
