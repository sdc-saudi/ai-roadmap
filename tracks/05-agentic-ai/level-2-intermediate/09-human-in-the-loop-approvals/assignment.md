# الواجب الخفيف — `Human-in-the-loop approvals` | الموافقات البشرية داخل الحلقة (HITL)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** إضافة فحص حد أقصى للموافقة وتجربة منع إعادة تنفيذ قرار مغلق

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) وتتبع حالات `AUTO_EXECUTED` و`PAUSED` و`APPROVED` و`REJECTED`.
2. **الخطوة 2:** عدّل `classify_risk` لتصنيف `send_status_email` بمستوى `LOW` إذا كان المستلم ينتهي بالنطاق `@sdc.sa`، وبمستوى `MEDIUM` لأي نطاق خارجي.
3. **الخطوة 3:** اختبر استدعاء `agent.resolve(...)` مرتين لنفس `approval_id` وتأكد من إرجاع `status == "already_resolved"` دون إعادة تنفيذ الأداة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تنفيذ البريد الداخلي `@sdc.sa` تلقائياً وتعليق البريد الخارجي للمراجعة.
- [ ] عدم تنفيذ أداة `issue_refund` مرتين عند تكرار استدعاء `resolve()` لنفس المعرف.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/hitl_approval_gate.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. سجّل دالة تجريبية للأداة `send_status_email` داخل قاموس `executors` في `main()`.
2. راجع شرط `if cp.status != "PENDING"` الموجود في `resolve()`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
