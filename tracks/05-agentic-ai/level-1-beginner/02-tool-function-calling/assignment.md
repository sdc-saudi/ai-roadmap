# الواجب الخفيف — `Tool/function calling` | استدعاء الأدوات والدوال (Tool Calling)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** إضافة أداة جديدة مع فحص صارم للمعاملات والنطاقات

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) وتتبع رسائل `ToolResult` لكل من الحالات السليمة والخاطئة.
2. **الخطوة 2:** أضف دالة `estimate_retry_wait(attempt: int, base_seconds: float = 1.5)` ترفض `attempt < 1`.
3. **الخطوة 3:** سجّل الدالة في `build_default_registry()` واختبر استدعاءها بصيغة `JSON` سليمة وبمعامل `attempt=0`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ظهور `estimate_retry_wait` في مخرجات `registry.list_schemas()`.
- [ ] نجاح الاستدعاء السليم وإرجاع `ok=False` عند تمرير `attempt=0` أو معامل غير مسجل.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/tool_calling_dispatcher.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `ParamSpec` لتحديد النوع `int` و`float` وتعيين القيمة الافتراضية `1.5`.
2. تأكد من رفع `ValueError` عند `attempt < 1` ليحوله `dispatch_json` إلى `ToolResult(ok=False)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
