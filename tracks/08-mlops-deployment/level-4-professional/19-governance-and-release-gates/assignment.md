# الواجب الخفيف — `Governance and release gates` | الحوكمة وبوابات الإطلاق الإنتاجي

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** استكمال ورقة العمل [`worksheet.md`](worksheet.md) وتوسيع المدقق ببوابة سادسة للتحقق من توثيق البطاقة النموذجية (`Model Card`) والبيانات المرجعية.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) وعبّئ جميع الخانات والتحليلات في [`worksheet.md`](worksheet.md).
2. **الخطوة 2:** أضف حقلاً جديداً `model_card_signed: bool = False` إلى `ReleaseCandidate` وأضف بوابة `"model_card_governance"` في `audit_release_candidate` تتحقق من `rc.model_card_signed is True`.
3. **الخطوة 3:** أنشئ مرشحاً جديداً `fraud-v4.4-rc1` يستوفي البوابات الخمس الأولى لكنه يفتقد `model_card_signed=True`، وتأكد من إيقافه بحالة `"BLOCKED"`.
4. **الخطوة 4:** تأكد من مرور `fraud-v4.3-rc2` بعد تمرير `model_card_signed=True`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استكمال جميع الحقول التحليلية وجدول القرار في [`worksheet.md`](worksheet.md).
- [ ] منع الترقية عند غياب توقيع البطاقة النموذجية (`model_card_governance`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/release_gate_auditor.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف تصدير سجل القرار الموقّع بصيغة سطر `JSON` جاهز للإلحاق بملف تدقيق غير قابل للتعديل (`Append-Only Audit Trail`).

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف `"model_card_governance": rc.model_card_signed` داخل قاموس `gate_results`.
2. حافظ على ثبات ترتيب الحقول في `json.dumps(..., sort_keys=True)` لضمان حتمية بصمة `audit_digest`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
