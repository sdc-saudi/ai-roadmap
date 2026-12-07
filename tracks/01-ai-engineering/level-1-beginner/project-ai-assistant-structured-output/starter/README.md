# Starter Kit — AI Assistant with Structured Output

نواة عملية لمشروع المستوى المبتدئ تعمل مباشرة بمكتبات Python القياسية (وضع `Offline Mock`) مع بنية جاهزة لتوصيل أي API حقيقي.

## التشغيل السريع

```bash
python3 assistant.py
```

## خطوات التطوير المقترحة
1. استبدل أو وسّع `MockAssistantModel` بمحوّل يتصل بمزوّد LLM عبر `os.getenv("OPENAI_API_KEY")` عند توفره.
2. أضف ملف `tests/test_assistant.py` يغطي 10 حالات واقعية (شكاوى فوترة، أعطال تقنية، استفسارات عامة).
3. أضف تسجيل إجمالي الرموز والتكلفة التقديرية لكل تذكرة.
