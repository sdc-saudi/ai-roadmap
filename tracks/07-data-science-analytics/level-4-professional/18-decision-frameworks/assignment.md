# الواجب الخفيف — `Decision frameworks` | أطر اتخاذ القرار المبني على البيانات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إكمال جدول الأرقام في [`worksheet.md`](worksheet.md) وإضافة تحليل نقطة التعادل (`Worst-Case Sensitivity`) في السكربت.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح ورقة العمل [`worksheet.md`](worksheet.md) وشغّل السكربت [`examples/decision_scoring_matrix.py`](examples/decision_scoring_matrix.py) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** املأ القيم المحسوبة من تشغيل `decision_scoring_matrix.py` في جدول [`worksheet.md`](worksheet.md).
3. **الخطوة 3:** أضف مبادرة رابعة إلى `candidates` باسم `'Self-Serve Export CSV'` (`reach=900, impact=1.0, confidence=0.95, effort=1.5, cost=12000`) بسيناريوهات مجموع احتمالها `1.0`.
4. **الخطوة 4:** أضف فحص `assert` يتحقق من رفض `expected_net_value_sar()` بإطلاق `ValueError` إذا كان مجموع الاحتمالات `0.9` بدلاً من `1.0`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تعبئة كافة الحقول الفارغة في [`worksheet.md`](worksheet.md) بدقة.
- [ ] نجاح التحقق من `ValueError` عند اختلال مجموع الاحتمالات عن `1.0`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/decision_scoring_matrix.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. مجموع احتمالات السيناريوهات الثلاثة يجب أن يساوي `1.0` تماماً (مثل `0.2 + 0.6 + 0.2`).
2. تذكر استخدام `try ... except ValueError:` لاختبار الفشل الآمن في `main()`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
