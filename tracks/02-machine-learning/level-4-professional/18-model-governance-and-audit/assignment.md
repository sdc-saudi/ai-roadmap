# الواجب التطبيقي — `Model governance and audit` | حوكمة النماذج والتدقيق

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المستوى المحترف (`Professional`)
> **الهدف:** تشغيل مدقّق الحوكمة الآلي عبر الطرفية على ملفات `JSON` الثلاثة، وتعبئة جميع الخانات الفارغة في [`worksheet.md`](worksheet.md)، واختبار إضافة قاعدة حوكمة مخصصة للنسخ من الفئة المتوسطة (`tier_2_medium`).

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/governance_audit_scorer.py`](examples/governance_audit_scorer.py) على الملفات الثلاثة داخل `examples/artifacts/` وتحقق من رموز الخروج الحتمية (`0` للمعتمد و`1` للمرفوض و`2` للمشروط بمراجعة `CAB`).
2. **الخطوة 2:** استكمل جميع الخانات الفارغة (`[ ... ]` و`<!-- اكتب قرارك هنا -->`) وقوائم التحقق داخل [`worksheet.md`](worksheet.md) استناداً إلى مخرجات `--json`.
3. **الخطوة 3:** أنشئ ملف اختبار مؤقت بصيغة `JSON` داخل `/tmp` لنموذج فئة `tier_2_medium` يخالف فقط بند إقامة البيانات (`data_residency_region = "us-east-1"`) وتأكد أن المدقّق يرجع قرار `REJECTED` ورمز الخروج `1` بسبب خرق `PDPL`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] استكمال جميع الجداول ومربعات التحقق في [`worksheet.md`](worksheet.md) دون ترك خانات فارغة.
- [ ] التحقق من أن `rollback_verified = False` (عند اجتياز الموانع الصارمة) يُصدر قرار `CONDITIONAL_CAB_REVIEW` برمز خروج `2`.
- [ ] اجتياز بوابة الاختبارات الكاملة دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_governance_checkpoint.py
  ```

---

<details>
<summary>تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك قراءة رمز الخروج في الطرفية مباشرةً عبر `echo $?` بعد تشغيل `python3 examples/governance_audit_scorer.py --artifact ...`.
2. استخدم `examples/artifacts/credit_risk_v1_2_approved.json` كنقطة بداية لإنشاء ملف التجربة المؤقت في `/tmp`.

</details>

---

[العودة إلى صفحة المحطة](README.md)
