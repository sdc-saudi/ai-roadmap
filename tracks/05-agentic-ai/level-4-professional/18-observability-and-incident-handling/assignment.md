# الواجب الخفيف — `Observability and incident handling` | المراقبة والتعامل مع الحوادث

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** إضافة كاشف تضخم التكلفة وإعادة ضبط مفتاح الإيقاف بعد التعافي

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/observability_killswitch.py`](examples/observability_killswitch.py) وراجع تفاصيل الحادث المولد عند ارتفاع `loop_rate`.
2. **الخطوة 2:** أضف عتبة `max_avg_cost_usd: float = 0.015` إلى `ObservabilityMonitor` تطلق تنبيه `SEV2` عند تجاوز متوسط تكلفة التشغيل للعتبة.
3. **الخطوة 3:** أضف دالة `reset_kill_switch(self, operator: str, reason: str)` لتسجيل التعافي بعد التحقق من إصلاح السبب الجذري.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إطلاق `SEV2` عند اختبار نافذة ذات متوسط تكلفة `0.022` دولار.
- [ ] عودة `kill_switch_active` إلى `False` بعد استدعاء `reset_kill_switch` مع توثيق الحدث.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/observability_killswitch.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. احسب `avg_cost = sum(e.cost_usd for e in events) / n` وقارنه بالحد `self.max_avg_cost_usd`.
2. أضف سجل تدقيق داخل `self.incidents` عند استدعاء `reset_kill_switch`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
