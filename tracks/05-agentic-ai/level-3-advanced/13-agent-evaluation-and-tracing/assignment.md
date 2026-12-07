# الواجب الخفيف — `Agent evaluation and tracing` | تقييم وتتبع مسارات الوكلاء

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة كشف الشجرة المكسورة (Orphan Spans) وحساب زمن المسار الحرج

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) وقارن أرقام `Clean Run` أمام `Noisy Run`.
2. **الخطوة 2:** اكتب دالة `find_orphan_spans(spans: list[Span]) -> list[str]` تكتشف أي `parent_span_id` غير موجود ضمن `span_id` في المسار.
3. **الخطوة 3:** أضف حساب نسبة نجاح الأدوات `tool_ok_rate` (نسبة مقاطع `tool` ذات `status == "ok"`) إلى مخرجات `evaluate_trace`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إرجاع قائمة فارغة للمسار السليم وإرجاع معرف المقطع اليتيم في اختبار سلبي.
- [ ] تراجع `tool_ok_rate` في `Run B` إلى `0.667` بسبب خطأ `wrong_weather_tool`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/agent_tracer_evaluator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. اجمع كل `span_id` في مجموعة `known_ids = {s.span_id for s in spans}` ثم افحص كل `s.parent_span_id is not None`.
2. احسب `tool_ok = sum(1 for s in spans if s.kind == "tool" and s.status == "ok")`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
