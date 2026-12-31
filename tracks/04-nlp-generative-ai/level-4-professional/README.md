[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** اللغة والذكاء التوليدي (`NLP & Generative AI`) · **المحطات:** `16b` – `20` · **المشروع الختامي:** [`project-production-genai-service-safety-tests`](project-production-genai-service-safety-tests/README.md)

ينقل هذا المستوى المتعلمين إلى **الهندسة الإنتاجية لأنظمة الذكاء التوليدي (`Production GenAI Systems`)**: تدريب نماذج الاستدلال عبر `RLVR` وخوارزمية `GRPO` وتوسيع حوسبة وقت الاختبار (`Pass@k` و`Self-Consistency` و`Step-Level PRM`)، وتسريع الاستدلال عبر فك الترميز التخميني غير الفاقد للدقة والتكميم المدرك للتفعيلات (`INT8 / AWQ INT4`) وفيزياء `KV-Cache / PagedAttention`، وإجراء اختبارات الاختراق الهجومية متعددة المتجهات (`Red Teaming`) مع قاضٍ عصبي مستقل وقياس كمون البث المتزامن، وحوكمة البيانات والخصوصية السعودية (`SDAIA/PDPL`) مع تدوير مفاتيح `HMAC-SHA256` وتدقيق تذكّر الكناري على `Qwen2ForCausalLM`، وأخيراً بناء تطبيق خدمة `FastAPI` مكمّم ومقيّد عبر `FSM` ومزوّد بتتبّع `OpenTelemetry GenAI` وحاوية `Docker` إنتاجية.

*(ملاحظة: دُمجت موضوعات بوابات النماذج والتوجيه والتخزين المؤقت وقابلية التوسّع في [المسار `01` — المحطة `12`](../../01-ai-engineering/level-3-advanced/12-model-routing-and-caching/README.md) و[المسار `01` — المحطة `15`](../../01-ai-engineering/level-4-professional/15-architecture-and-scalability/README.md).)*

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16b** | [نماذج الاستدلال وخوارزمية `GRPO` وتوسيع حوسبة وقت الاختبار — **Reasoning models, GRPO and test-time compute**](16b-reasoning-models-grpo-and-test-time-compute/README.md) | Colab Notebook | [`grpo_and_test_time_compute.py`](16b-reasoning-models-grpo-and-test-time-compute/examples/grpo_and_test_time_compute.py) |
| **17** | [كفاءة الاستدلال والتكميم وفك الترميز التخميني — **Inference efficiency and quantization**](17-inference-efficiency-and-quantization/README.md) | Colab Notebook | [`kv_cache_and_quantization.py`](17-inference-efficiency-and-quantization/examples/kv_cache_and_quantization.py) |
| **18** | [القياس المعياري للكمون واختبار الاختراق الهجومي — **Benchmarking and red teaming**](18-benchmarking-and-red-teaming/README.md) | Colab Notebook | [`red_team_benchmark_runner.py`](18-benchmarking-and-red-teaming/examples/red_team_benchmark_runner.py) |
| **19** | [حوكمة البيانات والخصوصية وتدقيق التذكّر — **Data governance and privacy**](19-data-governance-and-privacy/README.md) | Case Study Worksheet | [`worksheet.md`](19-data-governance-and-privacy/worksheet.md) · [`privacy_governance_auditor.py`](19-data-governance-and-privacy/examples/privacy_governance_auditor.py) |
| **20** | [تطبيق ذكاء توليدي إنتاجي عبر `FastAPI` وفك ترميز مقيّد و`OpenTelemetry` — **Production GenAI application**](20-production-genai-application/README.md) | Colab Notebook | [`production_genai_app.py`](20-production-genai-application/examples/production_genai_app.py) |
| **التخرّج** | [**مشروع المستوى: خدمة ذكاء توليدي مكمّمة وموثّقة المصدر ببوابة سلامة CI — Production GenAI service with safety tests**](project-production-genai-service-safety-tests/README.md) | Capstone Project | [`starter/genai_service.py`](project-production-genai-service-safety-tests/starter/genai_service.py) · [`starter/Dockerfile`](project-production-genai-service-safety-tests/starter/Dockerfile) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16b](16b-reasoning-models-grpo-and-test-time-compute/README.md)
