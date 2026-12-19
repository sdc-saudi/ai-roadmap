<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 01 — هندسة الذكاء الاصطناعي | AI Engineering

> بناء أنظمة وتطبيقات ذكاء اصطناعي متكاملة من واجهات النماذج وخطوط الاسترجاع (RAG) إلى التقييم والمراقبة والتوسع الإنتاجي.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Git + APIs` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Git + APIs"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [أنظمة الذكاء الاصطناعي ودورة حياتها — **AI systems & lifecycle**](level-1-beginner/01-ai-systems-and-lifecycle/README.md) | Colab Notebook | 90د | [Anthropic — Building Effective Agents & AI Workflows](https://www.anthropic.com/research/building-effective-agents) · [OpenAI API — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) · [HTTPX — Official Documentation](https://www.python-httpx.org/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/01-ai-systems-and-lifecycle/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [واجهات النماذج والرموز والسياق — **Model APIs, tokens & context**](level-1-beginner/02-model-apis-tokens-and-context/README.md) | Colab Notebook | 105د | [OpenAI tiktoken — Fast BPE Tokenizer](https://github.com/openai/tiktoken) · [OpenAI API — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) · [Claude Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/02-model-apis-tokens-and-context/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [هندسة الأوامر والمخرجات المهيكلة — **Prompt design & structured output**](level-1-beginner/03-prompt-design-and-structured-output/README.md) | Colab Notebook | 135د | [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Pydantic v2 — Validators & JSON Schema](https://docs.pydantic.dev/latest/concepts/validators/) · [Claude Docs — Prompt Engineering Overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03b | [مجموعات التقييم واختبارات التراجع — **Evaluation datasets and regression**](level-1-beginner/03b-evaluation-datasets-and-regression/README.md) | Colab Notebook | 150د | [Promptfoo — Open-Source LLM Evaluation & Regression](https://www.promptfoo.dev/docs/intro/) · [Evidently AI — LLM-as-a-Judge Complete Guide](https://www.evidentlyai.com/llm-guide/llm-as-a-judge) · [Claude Docs — Define Success Criteria & Evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/03b-evaluation-datasets-and-regression/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء — **AI UX and error handling**](level-1-beginner/04-ai-ux-and-error-handling/README.md) | Colab Notebook | 120د | [OpenAI API — Streaming Responses Guide](https://developers.openai.com/api/docs/guides/streaming-responses) · [FastAPI — StreamingResponse Documentation](https://fastapi.tiangolo.com/advanced/custom-response/) · [Tenacity — Exponential Backoff & Jitter](https://tenacity.readthedocs.io/en/latest/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/04-ai-ux-and-error-handling/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [مساعد ذكي بمخرجات مهيكلة — **AI assistant with structured output**](level-1-beginner/project-ai-assistant-structured-output/README.md) (`8س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [AWS Certified AI Practitioner (AIF-C01)](https://aws.amazon.com/certification/certified-ai-practitioner/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 05 | [خدمات FastAPI والبرمجة غير المتزامنة — **FastAPI & async services**](level-2-intermediate/05-fastapi-and-async-services/README.md) | Colab Notebook | 135د | [FastAPI — Concurrency and async / await](https://fastapi.tiangolo.com/async/) · [FastAPI — Lifespan Dependencies & Startup/Shutdown](https://fastapi.tiangolo.com/advanced/lifespan/) · [FastAPI — Handling Errors & Custom Exception Handlers](https://fastapi.tiangolo.com/tutorial/handling-errors/) · [FastAPI — Async Tests (HTTPX ASGITransport)](https://fastapi.tiangolo.com/advanced/async-tests/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/05-fastapi-and-async-services/notebook.ipynb) | ✅ Verified Lab (T1) |
| 05b | [بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات — **Provider gateways, prompt caching & tool calling**](level-2-intermediate/05b-provider-gateways-prompt-caching-and-tool-calling/README.md) | Colab Notebook | 150د | [OpenAI API — Function Calling (Tools) Guide](https://developers.openai.com/api/docs/guides/function-calling) · [OpenAI API — Reasoning Models & Effort Budgets](https://developers.openai.com/api/docs/guides/reasoning) · [Claude Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) · [Claude Docs — Extended Thinking & Budget Tokens](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) · [Cloudflare AI Gateway — Overview & Caching/Routing](https://developers.cloudflare.com/ai-gateway/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/05b-provider-gateways-prompt-caching-and-tool-calling/notebook.ipynb) | ✅ Verified Lab (T1) |
| 06 | [التمثيلات الدلالية والبحث الدلالي — **Embeddings and semantic search**](level-2-intermediate/06-embeddings-and-semantic-search/README.md) | Colab Notebook | 135د | [OpenAI API — Vector Embeddings Guide](https://developers.openai.com/api/docs/guides/embeddings) · [Hugging Face — Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka) · [Sentence Transformers — Semantic Textual Similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html) · [BAAI/bge-m3 — Multilingual & Multi-Granularity Embeddings](https://huggingface.co/BAAI/bge-m3) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/06-embeddings-and-semantic-search/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07 | [مخازن المتجهات والفهرسة — **Vector stores and indexing**](level-2-intermediate/07-vector-stores-and-indexing/README.md) | Colab Notebook | 135د | [Qdrant Documentation — HNSW Indexing & Configuration](https://qdrant.tech/documentation/concepts/indexing/) · [Qdrant Documentation — Payload Filtering Concepts](https://qdrant.tech/documentation/concepts/filtering/) · [Pinecone — Hierarchical Navigable Small Worlds (HNSW)](https://www.pinecone.io/learn/series/faiss/hnsw/) · [pgvector — Open-Source Vector Similarity for PostgreSQL](https://github.com/pgvector/pgvector) · [LanceDB — Embedded Serverless Vector Database Docs](https://docs.lancedb.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/07-vector-stores-and-indexing/notebook.ipynb) | ✅ Verified Lab (T1) |
| 08 | [خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات القابل للتحقق — **RAG pipelines and citations**](level-2-intermediate/08-rag-pipelines-and-citations/README.md) | Colab Notebook | 165د | [Anthropic — Contextual Retrieval in AI Systems](https://www.anthropic.com/research/contextual-retrieval) · [Qdrant Documentation — Hybrid Search & Payload Filtering](https://qdrant.tech/documentation/search/filtering/) · [Pydantic v2 — Validation & Structured Schemas](https://pydantic.dev/docs/validation/latest/get-started/) · [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/08-rag-pipelines-and-citations/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المتوسط:** [نظام سؤال وجواب على المستندات مع استشهادات — **Document Q&A RAG with citations**](level-2-intermediate/project-document-qa-rag-citations/README.md) (`12س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [AWS Certified Generative AI Developer – Professional (AIP-C01)](https://aws.amazon.com/certification/certified-generative-ai-developer-professional/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 10 | [الاسترجاع المتقدم وإعادة الترتيب — **Advanced retrieval & reranking**](level-3-advanced/10-advanced-retrieval-and-reranking/README.md) | Colab Notebook | 135د | [Cormacks et al. — Reciprocal Rank Fusion Paper Summary & Elasticsearch RRF Docs](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) · [Ragas — RAG Evaluation Framework Docs](https://docs.ragas.io/en/stable/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 11 | [التكامل متعدد الوسائط — **Multimodal integrations**](level-3-advanced/11-multimodal-integrations/README.md) | Colab Notebook | 135د | [OpenAI — Vision & Multimodal Images Guide](https://developers.openai.com/api/docs/guides/images-vision) · [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/11-multimodal-integrations/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 12 | [توجيه النماذج والتخزين المؤقت — **Model routing and caching**](level-3-advanced/12-model-routing-and-caching/README.md) | Colab Notebook | 135د | [OpenAI — Prompt Caching & Latency Optimization](https://developers.openai.com/api/docs/guides/prompt-caching) · [Redis Docs — Semantic Caching Guide](https://redis.io/docs/latest/develop/use-cases/semantic-cache/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/12-model-routing-and-caching/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 13 | [حقن الأوامر والتحكم بالوصول — **Prompt injection and access control**](level-3-advanced/13-prompt-injection-and-access-control/README.md) | Colab Notebook | 135د | [OWASP Top 10 for LLM Applications — LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/13-prompt-injection-and-access-control/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 14 | [التتبع والمراقبة اللحظية للأنظمة — **Tracing and observability**](level-3-advanced/14-tracing-and-observability/README.md) | Colab Notebook | 135د | [OpenTelemetry — Traces & Spans Concepts](https://opentelemetry.io/docs/concepts/signals/traces/) · [Langfuse — Open-Source LLM Observability Docs](https://langfuse.com/docs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/14-tracing-and-observability/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [خدمة RAG متعددة الوسائط مع حزمة تقييم — **Multimodal RAG service with eval suite**](level-3-advanced/project-multimodal-rag-eval-suite/README.md) (`17س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Azure AI Apps and Agents Developer (AI-103)](https://learn.microsoft.com/en-us/credentials/certifications/azure-ai-apps-and-agents-developer-associate/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 15 | [المعمارية وقابلية التوسع — **Architecture and scalability**](level-4-professional/15-architecture-and-scalability/README.md) | Colab Notebook | 135د | [AWS Architecture Blog — Load Shedding & Graceful Degradation](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) · [OpenAI API — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/15-architecture-and-scalability/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 16 | [التكامل والتسليم المستمر والحاويات — **CI/CD and containers**](level-4-professional/16-cicd-and-containers/README.md) | Colab Notebook | 135د | [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/build/building/best-practices/) · [Docker Learn — Official Container Guides](https://docs.docker.com/learn/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/16-cicd-and-containers/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 17 | [الاعتمادية واختبارات التحمل — **Reliability and load testing**](level-4-professional/17-reliability-and-load-testing/README.md) | Colab Notebook | 135د | [Google SRE Book — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) · [Langfuse — Open-Source LLM Observability Docs](https://langfuse.com/docs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/17-reliability-and-load-testing/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 18 | [الحوكمة وتحسين التكلفة — **Governance and cost optimization**](level-4-professional/18-governance-and-cost-optimization/README.md) | Case Study Worksheet | 105د | [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) · [Pydantic v2 — Validation Docs](https://pydantic.dev/docs/validation/latest/get-started/) | Worksheet | 🔧 قيد الترقية (T2) |
| 19 | [التقييم الإنتاجي والاستجابة للحوادث — **Production evaluation and incident response**](level-4-professional/19-production-evaluation-and-incident-response/README.md) | Colab Notebook | 135د | [Google SRE Book — Managing Incidents & Blameless Postmortems](https://sre.google/sre-book/managing-incidents/) · [Evidently AI — LLM Evaluation Guide](https://www.evidentlyai.com/llm-guide/llm-evaluation) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/19-production-evaluation-and-incident-response/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |

> 🏁 **مشروع المستوى المحترف:** [خدمة ذكاء اصطناعي جاهزة للإنتاج مع مراقبة — **Production-ready AI service with monitoring**](level-4-professional/project-production-ai-service-monitoring/README.md) (`25س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Microsoft AI-300 (MLOps & GenAIOps Engineer) or Cloud Professional](https://learn.microsoft.com/en-us/credentials/certifications/operationalizing-machine-learning-and-generative-ai-solutions/) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 04 — اللغة والذكاء التوليدي (NLP & Generative AI)**](../04-nlp-generative-ai/README.md) — معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة من التقطيع والتمثيلات النصية إلى RAG والضبط الدقيق بتقنية LoRA واختبارات الهلوسة والسلامة.
- [**المسار 05 — الوكلاء الأذكياء (Agentic AI)**](../05-agentic-ai/README.md) — تصميم وبناء الوكلاء الأذكياء من استدعاء الأدوات وواجهات MCP والموافقة البشرية إلى تنسيق الوكلاء المتعددين والحوكمة الإنتاجية.
- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
