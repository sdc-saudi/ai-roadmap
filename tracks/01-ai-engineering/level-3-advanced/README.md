[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتوسط](../level-2-intermediate/README.md) · [المستوى التالي: المحترف](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المحطات:** `10` – `14` (تشمل `11b`) · **المشروع الختامي:** [`project-multimodal-rag-eval-suite`](project-multimodal-rag-eval-suite/README.md)

يركّز هذا المستوى على نقل أنظمة الذكاء الاصطناعي من الأداء الأساسي إلى الكفاءة والأمان المتقدمين: البحث الهجين وإعادة الترتيب (`Hybrid Search + Reranking`)، دمج الوسائط المتعددة، هندسة السياق والنوافذ الطويلة، توجيه النماذج والتخزين المؤقت الدلالي (`>= 0.92`)، حماية الصلاحيات (`RBAC`) ضد حقن الأوامر، وتتبع المسارات التشغيلي بمعيار `OpenTelemetry GenAI`.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **10** | [الاسترجاع المتقدم وإعادة الترتيب — **Advanced retrieval & reranking**](10-advanced-retrieval-and-reranking/README.md) | Colab Notebook | [`hybrid_rrf_reranker.py`](10-advanced-retrieval-and-reranking/examples/hybrid_rrf_reranker.py) |
| **11** | [التكامل متعدد الوسائط — **Multimodal integrations**](11-multimodal-integrations/README.md) | Colab Notebook | [`multimodal_payload_router.py`](11-multimodal-integrations/examples/multimodal_payload_router.py) |
| **11b** | [هندسة السياق وأنماط النوافذ الطويلة — **Context engineering & long-context patterns**](11b-context-engineering-and-long-context-patterns/README.md) | Colab Notebook | [`context_engineering_lab.py`](11b-context-engineering-and-long-context-patterns/examples/context_engineering_lab.py) |
| **12** | [توجيه النماذج والتخزين المؤقت — **Model routing and caching**](12-model-routing-and-caching/README.md) | Colab Notebook | [`router_and_semantic_cache.py`](12-model-routing-and-caching/examples/router_and_semantic_cache.py) |
| **13** | [حقن الأوامر والتحكم بالوصول — **Prompt injection and access control**](13-prompt-injection-and-access-control/README.md) | Colab Notebook | [`rbac_rag_security.py`](13-prompt-injection-and-access-control/examples/rbac_rag_security.py) |
| **14** | [التتبع والمراقبة اللحظية للأنظمة — **Tracing and observability**](14-tracing-and-observability/README.md) | Colab Notebook | [`ai_tracer.py`](14-tracing-and-observability/examples/ai_tracer.py) |
| **المشروع** | [**مشروع المستوى: خدمة RAG متعددة الوسائط مع حزمة تقييم — Multimodal RAG service with eval suite**](project-multimodal-rag-eval-suite/README.md) | Capstone Project | [`starter/multimodal_rag_pkg/app.py`](project-multimodal-rag-eval-suite/starter/multimodal_rag_pkg/app.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 10](10-advanced-retrieval-and-reranking/README.md)
