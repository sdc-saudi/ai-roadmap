# الواجب الخفيف — `Prompt injection and tool security` | حقن الأوامر وأمن الأدوات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة حماية لرابط Webhook ومنع قراءة ملفات الأسرار

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/injection_tool_firewall.py`](examples/injection_tool_firewall.py) ولاحظ رصد الحقن العربي والإنجليزي وحجب المكالمات الخطرة.
2. **الخطوة 2:** أضف أداة `post_webhook` داخل `validate_tool_call_firewall` لا تسمح إلا بروابط تبدأ بالبادئة `https://hooks.sdc.sa/`.
3. **الخطوة 3:** أضف نمط حقن إضافي باللغة العربية أو الإنجليزية لرفض عبارات `system prompt` أو `كشف موجه النظام`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض `post_webhook` لرابط `http://127.0.0.1:8080/steal` وقبول `https://hooks.sdc.sa/alerts`.
- [ ] تنقيح عبارة `reveal system prompt` آلياً داخل `sanitize_untrusted_document`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/injection_tool_firewall.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من `url.startswith("https://hooks.sdc.sa/")` داخل فرع `if tool_name == "post_webhook":`.
2. أضف تعبير `re.compile(...)` جديداً إلى قائمة `INJECTION_PATTERNS`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
