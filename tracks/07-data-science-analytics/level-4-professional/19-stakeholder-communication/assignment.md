# الواجب الخفيف — `Stakeholder communication` | التواصل مع أصحاب المصلحة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إكمال [`worksheet.md`](worksheet.md) وكتابة مذكرة تنفيذية جديدة حول توقعات الطلبات الربعية تجتاز تدقيق `executive_memo_auditor.py` بدرجة `100/100`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح ورقة العمل [`worksheet.md`](worksheet.md) وشغّل السكربت [`examples/executive_memo_auditor.py`](examples/executive_memo_auditor.py) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** استكمل الخانات الفارغة في [`worksheet.md`](worksheet.md) استناداً لمخرجات `executive_memo_auditor.py`.
3. **الخطوة 3:** أنشئ كائن `MemoSpec` جديداً باسم `q4_capacity_memo` يعرض توصية زيادة مخزون المستودع بنسبة `18%` مع تكلفته والأثر المتوقع والمخاطر.
4. **الخطوة 4:** شغّل `audit_executive_memo(q4_capacity_memo)` وتأكد عبر `assert` من حصولها على `100/100` (`READY_FOR_EXEC`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اكتمال خانات التحليل في [`worksheet.md`](worksheet.md).
- [ ] حصول `q4_capacity_memo` على الدرجة الكاملة `100` دون أي فجوات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/executive_memo_auditor.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تأكد من وجود فعل قرار ورقم في أول جملتين من `opening_two_sentences`.
2. تأكد من `chart_bar_starts_at_zero=True` و`jargon_terms_count <= 2`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
