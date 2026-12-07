# Starter Kit — Multi-agent workflow with tracing and tests

نواة عملية لمشروع المستوى المتقدم تجمع تنسيق الوكلاء المتعددين مع نقاط حفظ SQLite والتتبع والاختبارات بمكتبات Python القياسية.

## التشغيل السريع

```bash
python3 multi_agent_system.py
```

## خطوات التطوير المقترحة

1. أضف مصفاة حقن الأوامر (`sanitize_untrusted_document`) قبل إدخال نتائج الباحث للكاتب.
2. أضف حلقة مراجعة من جولتين بحيث يطلب المراجع تعديلاً إذا نقص حقل توصية.
3. احسب مؤشرات `tool_precision` و`step_efficiency` تلقائياً في نهاية كل تشغيل.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
