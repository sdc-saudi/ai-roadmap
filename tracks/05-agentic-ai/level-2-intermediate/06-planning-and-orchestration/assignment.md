# الواجب الخفيف — `Planning and orchestration` | التخطيط والتنسيق (Planning & Orchestration)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** إضافة عقدة إشعار نهائية والتحقق من فشل الاعتماد المفقود

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) وتتبع موجات التنفيذ وحالة كل عقدة.
2. **الخطوة 2:** أضف عقدة `notify_oncall` إلى `decompose_incident_goal` تعتمد على `draft_report` وأضف دالة تشغيل لها.
3. **الخطوة 3:** اختبر حالة مهمة تشير في `depends_on` إلى اسم غير موجود وتأكد من رفع `ValueError` واضح.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ظهور `notify_oncall` في الموجة الرابعة من المخرجات.
- [ ] تحول `notify_oncall` إلى `skipped_upstream_failed` عند محاكاة فشل `fetch_logs`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/dag_planner_orchestrator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف `TaskNode("notify_oncall", ..., depends_on=("draft_report",))` داخل `nodes`.
2. تحقق من أن `runners` يحتوي مفتاح `notify_oncall` في `main()`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
