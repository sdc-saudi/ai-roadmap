# الواجب الخفيف — `Long-running agents and recovery` | الوكلاء طويلو التشغيل والتعافي من الأخطاء

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة دالة لإعادة التشغيل من نقطة محددة (Replay from Step) ومسح ما بعدها

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) وتأكد من بقاء `exec_counts` مساوياً `1` لكل خطوة.
2. **الخطوة 2:** أضف دالة `invalidate_from(self, run_id: str, step_keys: list[str])` تحذف نقاط الحفظ للخطوات المحددة من `step_checkpoints`.
3. **الخطوة 3:** اختبر حذف نقطة حفظ `publish_report` ثم إعادة تشغيل `runner.run("RUN-700", steps)` لتتأكد من إعادة تنفيذ الخطوة الأخيرة فقط.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] بقاء `fetch_data` و`analyze` عند عداد `1` وصعود `publish_report` إلى `2`.
- [ ] إرجاع `status == "COMPLETED"` بعد الاستئناف الجزئي.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/durable_checkpoint_runner.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. نفّذ استعلام `DELETE FROM step_checkpoints WHERE run_id = ? AND step_key = ?` مع `conn.commit()`.
2. مرّر الخطوات اللاحقة إلى `invalidate_from` لضمان اتساق الاعتماديات.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
