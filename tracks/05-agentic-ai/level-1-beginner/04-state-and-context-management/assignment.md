# الواجب الخفيف — `State and context management` | إدارة الحالة والسياق

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** إضافة بوابة تقليم للملاحظات الطويلة وتوثيق عدد الرموز بعد كل دورة

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/state_context_manager.py`](examples/state_context_manager.py) وتفحّص مخرجات `render_prompt_window()`.
2. **الخطوة 2:** أضف دالة `truncate_observation(text: str, max_chars: int = 180)` تُستدعى قبل إضافة رسائل `role == "tool"`.
3. **الخطوة 3:** اختبر تمرير نتيجة أداة بطول `500` حرف وتحقق من بقاء `total_tokens() <= max_tokens` ووجود `INC-404`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تقليم مخرجات الأدوات الطويلة تلقائياً مع إشارة واضحة مثل `[truncated]`.
- [ ] استمرار بقاء جميع القيم في `scratchpad` داخل النافذة النهائية.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/state_context_manager.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. نفّذ الفحص داخل `add_message` عندما يكون `role == "tool"` و`len(content) > max_chars`.
2. تأكد ألا يمسّ التقليم قاموس `scratchpad` المهيكل.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
