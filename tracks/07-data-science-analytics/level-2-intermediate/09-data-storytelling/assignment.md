# الواجب الخفيف — `Data storytelling` | سرد القصص بالبيانات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** توسيع مولّد `SCQA` لإضافة قسم المخاطر والحد الأدنى للثقة والتحقق من قائمة عناوين متعددة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/scqa_narrative_builder.py`](examples/scqa_narrative_builder.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف مصفوفة من 3 عناوين ضعيفة واكتب بدائل قوية تجتاز `audit_slide_title()` بنسبة `100%`.
3. **الخطوة 3:** حدّث `build_scqa_brief` ليقبل قائمة `caveats: list[str]` ويطبعها في قسم `Risks & Caveats` أسفل الملخص.
4. **الخطوة 4:** أضف فحصاً يرفض `build_scqa_brief` إذا كانت `insights` فارغة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] نجاح جميع العناوين المعدّلة في اجتياز `audit_slide_title()`.
- [ ] ظهور قسم `Risks & Caveats` بوضوح ورفض القائمة الفارغة بإطلاق `ValueError`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/scqa_narrative_builder.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لرفض القائمة الفارغة: `if not insights: raise ValueError("At least one insight is required.")`.
2. تأكد من احتواء كل عنوان معدل على رقم أو نسبة وفعل حركة واضح.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
