# الواجب الخفيف — `End-to-end agent product` | منتج وكيل ذكي متكامل

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** إضافة حالة رفض HITL ومقارنة أثر تلاعب في سلسلة التدقيق

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) وتتبع القيود الستة داخل `prod.ledger.chain`.
2. **الخطوة 2:** أضف حالة خامسة يطلب فيها `operator` استرداداً ثم يرفضه المراجع `lead@sdc.sa` عبر `approve(..., approved=False)`.
3. **الخطوة 3:** أضف اختباراً يتحقق من رجوع `prod.ledger.verify() == False` إذا تم تعديل `detail` لأحد القيود بعد التنفيذ.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تسجيل حدث `HITL_REJECTED` في `prod.ledger.chain` ونجاح `verify()` قبل الاختبار السلبي.
- [ ] اكتشاف التعديل العمدي في سلسلة التدقيق وإرجاع `False`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/end_to_end_agent_product.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لاحظ أن `approve()` يدعم بالفعل `approved=False` ويسجل `HITL_REJECTED`.
2. نفّذ اختبار التلاعب على نسخة مستقلة أو في نهاية `main()` بعد تأكيد الحالة السليمة.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
