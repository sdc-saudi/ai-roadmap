[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى التالي: المتقدم](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المحطات:** `05`، `05b`، `06` – `08` *(انتقلت محطة التقييم الآلي إلى المستوى المبتدئ برقم `03b` لاعتماد منهجية التقييم أولاً)* · **المشروع الختامي:** [`project-document-qa-rag-citations`](project-document-qa-rag-citations/README.md)

ينتقل هذا المستوى من استدعاء النموذج المفرد إلى بناء خدمات غير متزامنة عالية الأداء (`FastAPI & Async`) وبوابات مزودين موحدة (`Provider Gateways`, `Prompt Caching`, `Reasoning Budgets` & `Typed Tool Calling`)، ثم تصميم أنظمة **التوليد المعزز بالاسترجاع (`RAG`)** بالكامل: من التمثيلات الدلالية ومخازن المتجهات إلى الاستشهاد الصارم بالمصادر واختبارات التحقق متعددة الطبقات.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **05** | [خدمات FastAPI والبرمجة غير المتزامنة — **FastAPI & async services**](05-fastapi-and-async-services/README.md) | Colab Notebook | [`async_ai_service.py`](05-fastapi-and-async-services/examples/async_ai_service.py) |
| **05b** | [بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات — **Provider gateways, prompt caching & tool calling**](05b-provider-gateways-prompt-caching-and-tool-calling/README.md) | Colab Notebook | [`provider_gateway.py`](05b-provider-gateways-prompt-caching-and-tool-calling/examples/provider_gateway.py) |
| **06** | [التمثيلات الدلالية والبحث الدلالي — **Embeddings and semantic search**](06-embeddings-and-semantic-search/README.md) | Colab Notebook | [`semantic_search_engine.py`](06-embeddings-and-semantic-search/examples/semantic_search_engine.py) |
| **07** | [مخازن المتجهات والفهرسة — **Vector stores and indexing**](07-vector-stores-and-indexing/README.md) | Colab Notebook | [`vector_indexing_lab.py`](07-vector-stores-and-indexing/examples/vector_indexing_lab.py) |
| **08** | [خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات القابل للتحقق — **RAG pipelines and citations**](08-rag-pipelines-and-citations/README.md) | Colab Notebook | [`rag_pipeline.py`](08-rag-pipelines-and-citations/examples/rag_pipeline.py) |
| **المشروع** | [**مشروع المستوى: نظام سؤال وجواب على المستندات مع استشهادات — Document Q&A RAG with citations**](project-document-qa-rag-citations/README.md) | Capstone Project | [`starter/rag_qa_pkg/app.py`](project-document-qa-rag-citations/starter/rag_qa_pkg/app.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 05](05-fastapi-and-async-services/README.md)
