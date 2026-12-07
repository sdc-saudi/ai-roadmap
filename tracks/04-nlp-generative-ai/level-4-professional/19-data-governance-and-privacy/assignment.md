# الواجب الخفيف — `Data governance and privacy` | حوكمة البيانات والخصوصية

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** استكمال ورقة [`worksheet.md`](worksheet.md) وتوسيع المدقق برفض البيانات المصنفة `'restricted'` من مغادرة الاستضافة المحلية.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/privacy_governance_auditor.py`](examples/privacy_governance_auditor.py) وسجّل النتائج الكاملة داخل [`worksheet.md`](worksheet.md).
2. **الخطوة 2:** أضف حقلاً جديداً `data_classification: str = 'confidential'` إلى `GovernanceConfig` وقيداً يرفض الإرسال السحابي الخارجي إذا كانت البيانات `'restricted'` مع وجود `uses_external_api=True`.
3. **الخطوة 3:** أضف نمط كشف جديد في `PII_RULES` للبطاقات البنكية (`16` رقماً متصلة أو مفصولة بشرطة) واختبر استبدالها بالوسم `[CARD]`.
4. **الخطوة 4:** تحقق من أن نسخة `v1.1` تستمر في نيل حالة `'APPROVED'` عند الالتزام بالاستضافة المحلية.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تعبئة كافة الحقول الفارغة في [`worksheet.md`](worksheet.md) بأرقام دقيقة.
- [ ] تنقيح أرقام البطاقات المكوّنة من 16 خانة واستبدالها بالوسم `[CARD]` ومنع إرسال البيانات `'restricted'` لواجهة خارجية.
- [ ] نجاح التشغيل المحلي دون أخطاء.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/privacy_governance_auditor.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف دالة `prune_expired_logs(records, max_age_days=30)` تحذف تلقائياً السجلات الأقدم من مدة الاحتفاظ المعتمدة.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. نمط البطاقة البنكية البسيط: `r'\b(?:\d{4}[- ]?){3}\d{4}\b'`، وضعه قبل أنماط الأرقام الأقصر حتى لا يتداخل.
2. في `audit_governance_compliance`: تحقق من `if cfg.data_classification == 'restricted' and cfg.uses_external_api: violations.append(...)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
