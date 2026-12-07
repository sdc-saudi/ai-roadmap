# الواجب الخفيف — `Model governance and audit` | حوكمة النماذج والتدقيق

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** تعبئة أرقام [`worksheet.md`](worksheet.md) وتطوير `evaluate_governance_gates` لإضافة تحذير المراقبة عند غياب اختبار التراجع.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/governance_audit_scorer.py`](examples/governance_audit_scorer.py) ووثّق نتائج النسختين في [`worksheet.md`](worksheet.md).
2. **الخطوة 2:** أنشئ نسخة ثالثة في `main()` باسم `conditional_candidate` تستوفي جميع البوابات ما عدا `rollback_verified=False`.
3. **الخطوة 3:** تحقق من أن القرار الناتج للنسخة الثالثة هو `"CONDITIONAL"` مع وجود تحذير واحد في `warnings`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اكتمال الخانات العددية والنصية داخل [`worksheet.md`](worksheet.md) بدقة.
- [ ] حصول `conditional_candidate` على قرار `CONDITIONAL` لا `APPROVED` ولا `BLOCKED`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/governance_audit_scorer.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. انسخ `remediated_candidate` وعدّل قيمة `rollback_verified=False` ثم مرّره إلى `evaluate_governance_gates(...)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
