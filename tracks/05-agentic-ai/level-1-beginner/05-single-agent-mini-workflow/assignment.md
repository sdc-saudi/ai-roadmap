# الواجب الخفيف — `Single-agent mini workflow` | سير عمل مصغر لوكيل واحد

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** إضافة أداة ثالثة والتحقق من حد الخطوات في حالة طلب مركب

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/single_agent_react.py`](examples/single_agent_react.py) وراقب الفرق بين المسار الطبيعي ومسار `loop_stopped`.
2. **الخطوة 2:** أضف أداة `check_sla` إلى `MiniToolset` لقراءة سياسة `sla` وإدراجها في `_plan_next` عند ورود كلمة `sla` في الهدف.
3. **الخطوة 3:** اختبر تشغيلاً بحد `max_steps=1` لهدف يتطلب خطوتين وتأكد من إرجاع `status == "max_steps_reached"`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إتمام مهمة من 3 خطوات بنجاح عند `max_steps=5`.
- [ ] رجوع `status == "max_steps_reached"` عند `max_steps=1` دون انهيار.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/single_agent_react.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من `"sla" in lower and "check_sla" not in done_tools` داخل `_plan_next`.
2. تأكد أن `AgentOutcome.steps_used` يساوي `self.max_steps` عند الوصول للحد.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
