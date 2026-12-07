# الواجب الخفيف — `APIs and JSON schemas` | واجهات البرمجة ومخططات JSON للأدوات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** توسيع عقد التذكرة ليشمل حقل البريد والتحقق من التوافق وعدم التكرار

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/api_schema_validator.py`](examples/api_schema_validator.py) وراجع تفاصيل الاستجابات `201`، `409`، `400`، `200`.
2. **الخطوة 2:** أضف خاصية اختيارية `channel` إلى `TICKET_CREATE_SCHEMA` بقيم `enum: ["web", "email", "slack"]`.
3. **الخطوة 3:** أضف اختباراً في `main()` يتحقق من رفض `channel="sms"` برمز `400` وقبول `channel="slack"` برمز `201`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض `channel="sms"` مع ظهور مسار الخطأ `$.channel` في الاستجابة.
- [ ] بقاء عدد التذاكر ثابتاً عند إعادة إرسال نفس الطلب بنفس `Idempotency-Key`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/api_schema_validator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف `"channel": {"type": "string", "enum": ["web", "email", "slack"]}` داخل `properties` بدون إضافتها إلى قائمة `required` لتبقى اختيارية.
2. تحقق من أن `validate_json_schema` يفحص `enum` بعد التأكد من النوع.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
