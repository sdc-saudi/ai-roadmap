# حزمة البداية — خدمة سؤال وجواب على المستندات مع استشهادات (`sdc-document-qa-rag`)

حزمة `Python` معيارية مبنية فوق `FastAPI` و`QdrantClient` و`BM25Okapi` و`Pydantic v2` لمشروع المستوى المتوسط (`Level 2 Capstone`)، تعمل بالوضعين الحي (`MODE=LIVE_API`) والحتمي (`MODE=OFFLINE_VCR_CASSETTE`) عبر `respx`.

## هيكل الحزمة

| الملف أو المجلد | المسؤولية الهندسية |
| :--- | :--- |
| [`pyproject.toml`](pyproject.toml) | تعريف الحزمة والاعتماديات الفعلية (`fastapi`، `pydantic`، `qdrant-client`، `rank-bm25`، `httpx`، `respx`، `numpy`) ونقطة التشغيل `sdc-rag-qa` |
| [`rag_qa_pkg/schemas.py`](rag_qa_pkg/schemas.py) | عقود `Pydantic v2` الصارمة (`extra="forbid"`، و`@model_validator` لثوابت الامتناع والادعاءات، وعقود `QARequest` و`QAResponseEnvelope` و`HealthResponse`) |
| [`rag_qa_pkg/embeddings.py`](rag_qa_pkg/embeddings.py) | التطبيع الإملائي العربي/الإنجليزي، والمضمّن المرجعي الحتمي لبيئة الاختبار (`32d` بمحور مستقل تماماً للاستعلامات خارج النطاق)، ومحول `OpenAI /v1/embeddings` عبر `httpx` |
| [`rag_qa_pkg/retriever.py`](rag_qa_pkg/retriever.py) | المسترجع الهجين المعزول بالمستأجرين (`QdrantClient(":memory:")` + `BM25Okapi` + دمج `RRF`) مع ترشيح مسبق صارم لحقل `tenant_id` و`doc_type` |
| [`rag_qa_pkg/verifier.py`](rag_qa_pkg/verifier.py) | المدقق البرمجي متعدد الطبقات: التحقق من الوسوم السطرية `[POL-XX]`، ومعرّف المقطع، والاقتباس الحرفي المطبّع، والأرقام الآمنة ضد المعرّفات (`POL-02` و`KB-02` و`ERR-409`) |
| [`rag_qa_pkg/provider.py`](rag_qa_pkg/provider.py) | عميل `httpx.AsyncClient` الثنائي الوضع (`OpenAI Responses API` في الوضع الحي مقابل `RecordedQAVCRRouter` عبر `respx` في الاختبار الحتمي) |
| [`rag_qa_pkg/app.py`](rag_qa_pkg/app.py) | تطبيق `FastAPI` الإنتاجي مع دورة حياة `lifespan` لفهرسة `24` مقطعاً عند الإقلاع ومساري `GET /health` و`POST /v1/qa` وسياسة الإغلاق الآمن (`fail_closed`) |
| [`rag_qa_pkg/evaluator.py`](rag_qa_pkg/evaluator.py) | بوابة التقييم الذهبي غير المتزامنة عبر `httpx.ASGITransport` لقياس `Hit@3` و`MRR` و`Citation Precision` و`Abstention Accuracy` وعزل المستأجرين |
| [`rag_qa_pkg/cli.py`](rag_qa_pkg/cli.py) | واجهة سطر الأوامر للتشغيل التوضيحي (`--demo`) أو تشغيل بوابة التقييم الذهبي (`--eval`) أو الوضع الحي (`--live`) |
| [`fixtures/policy_corpus.json`](fixtures/policy_corpus.json) | `24` مقطع سياسات ثنائي اللغة (عربي وإنجليزي) عبر `4` مستأجرين و`5` فئات مستندات |
| [`fixtures/golden_qa_eval.jsonl`](fixtures/golden_qa_eval.jsonl) | `14` حالة تقييم ذهبية تغطي المرادفات العربية والأكواد الدقيقة والاستعلامات خارج النطاق وعزل المستأجرين |
| [`fixtures/recorded_qa_cassette.json`](fixtures/recorded_qa_cassette.json) | شريط استجابات `HTTP` مسجّل بصيغة `OpenAI Responses API` يشمل الإجابات الموثّقة والهجمات التضليلية وحالات الامتناع |

## أوامر التشغيل والاختبار

من داخل مجلد المشروع (`project-document-qa-rag-citations`):

```bash
# 1. تشغيل العرض التوضيحي لخدمة FastAPI بالوضع الحتمي (VCR Cassette)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m rag_qa_pkg.cli

# 2. تشغيل بوابة التقييم الذهبي لعدد 14 حالة ثنائية اللغة عبر ASGI
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m rag_qa_pkg.cli --eval

# 3. تشغيل حزمة اختبارات قبول المشروع الكاملة (11 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

[العودة إلى صفحة المشروع](../README.md)
