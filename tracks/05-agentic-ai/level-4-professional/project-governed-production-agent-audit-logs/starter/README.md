# Starter Kit — Governed production agent with audit logs

نواة عملية لمشروع المستوى المحترف: خدمة وكيل إنتاجية محكومة بمكتبات Python القياسية تجمع RBAC وHITL وKill-Switch وسلسلة تدقيق SHA-256.

## التشغيل السريع

```bash
python3 governed_agent_service.py
```

## خطوات التطوير المقترحة

1. أضف `CircuitBreaker` و`ToolSandbox` (فحص المسارات وهجمات `SSRF`) من محطتي `16` و`17` داخل طبقة التنفيذ.
2. صدّر سلسلة `AuditChain` إلى ملف `audit_ledger.jsonl` وتحقق من سلامتها عند إعادة التحميل.
3. أضف مجموعة اختبارات تغطي التلاعب بالسجل وتجاوز الميزانية واستئناف `SQLite`.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
