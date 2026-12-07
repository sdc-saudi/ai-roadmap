# Starter Kit — Document Q&A RAG with Citations

نواة تطبيق RAG على المستندات مع استشهادات مرقّمة وبوابة امتناع، تعمل بدون اعتماديات خارجية على `starter/sample_docs/sdc_guide.txt`.

## التشغيل السريع

```bash
python3 rag_app.py
```

## أفكار التطوير
- غلّف خط المعالجة بواجهة **FastAPI** (`POST /ask`، و`POST /ingest`).
- أضف استدعاء نموذج تضمين حقيقي أو LLM عبر `OPENAI_API_KEY` عند توفره، مع الإبقاء على وضع الاختبار المحلي للتكامل المستمر (`CI`).
- وسّع `sample_docs/` بعدة ملفات Markdown وحقّق `MRR >= 0.85` على `10+` أسئلة ذهبية.
