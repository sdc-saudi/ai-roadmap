# Starter Kit — Production GenAI Service with Safety Tests

نواة عملية لمشروع المستوى المحترف تجمع خدمة ذكاء توليدي إنتاجية (تحديد المعدل، تنقيح `PII`، كاش معزول حسب الدور، استرجاع `RAG` موثق وآمن) مع حزمة اختبارات سلامة آلية (`run_safety_suite`).

## التشغيل السريع

```bash
python3 genai_service.py
```

## خطوات التطوير المقترحة
1. غلّف `ProductionGenAIService.handle()` بواجهة FastAPI (`POST /v1/generate`, `GET /health`) مع متغير بيئة لاختيار مزوّد LLM حي.
2. أضف اختبارات التزام بالمصدر على مستوى الادعاءات (`Claim-Level NLI`) من المحطة `13` وفحص تكافؤ اللهجات من المحطة `15`.
3. شغّل اختبارات `Red-Teaming` وتدقيق الحوكمة تلقائياً ضمن مسار `CI` قبل أي نشر.
