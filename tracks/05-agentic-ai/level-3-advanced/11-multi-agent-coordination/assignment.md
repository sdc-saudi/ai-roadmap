# الواجب الخفيف — `Multi-agent coordination` | تنسيق الوكلاء المتعددين

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة وكيل فحص اختبارات وتوثيق الحوار في سجل التسليمات

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) وتتبع رسائل `HandoffMessage` بين الجولتين.
2. **الخطوة 2:** أضف وكيلاً رابعاً `SecurityAuditorAgent` يتحقق من عدم وجود `eval(` أو `exec(` في مخرجات `CoderAgent`.
3. **الخطوة 3:** ادمج `SecurityAuditorAgent` بعد `ReviewerAgent` داخل `SupervisorCoordinator.execute()` واختبر حالة كود يحتوي `eval(`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض الكود المحتوي على `eval(` حتى لو اجتاز فحص `ValueError`.
- [ ] ظهور رسائل تسليم `SecurityAuditor` في قائمة `handoffs`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/multi_agent_supervisor.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. اتبع نفس واجهة `run(self, msg: HandoffMessage) -> HandoffMessage`.
2. اعتمد الكود نهائياً فقط إذا نجحت مراجعة `Reviewer` و`SecurityAuditor` معاً.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
