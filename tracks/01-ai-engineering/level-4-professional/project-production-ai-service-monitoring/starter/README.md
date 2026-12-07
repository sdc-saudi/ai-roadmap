# Starter Kit — Production-Ready AI Service with Monitoring

نواة خدمة إنتاجية متكاملة تجمع: تحديد المعدل (`TokenBucket`)، الكاش وتوجيه النماذج، التتبع المنقّح من PII، ومراقب تنبيهات `SEV1/SEV2`.

## التشغيل السريع

```bash
python3 app.py
```

## خطوات الإكمال الإنتاجي
1. لفّ دالة `ProductionAIService.handle()` بمسار FastAPI (`POST /v1/ask`, `GET /health`).
2. استخدم [`Dockerfile.reference`](../../16-cicd-and-containers/examples/Dockerfile.reference) لبناء الصورة وتشغيلها محلياً.
3. أضف ملف اختبارات حمل ينفّذ `100` طلب متزامن ويتحقق من `SLO` وفق [`runbook_template.md`](runbook_template.md).
