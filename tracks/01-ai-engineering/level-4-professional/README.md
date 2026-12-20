[🏠 الرئيسية](../../../README.md) · [🗺️ فهرس المسار](../README.md) · [⬅️ المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المحطات:** `15` – `19` · **المشروع الختامي:** [`project-production-ai-service-monitoring`](project-production-ai-service-monitoring/README.md)

ينقل هذا المستوى النظام من الخدمة المتقدمة إلى **الاعتمادية الإنتاجية الكاملة**: معمارية التوسع وحماية الموارد (`Rate Limiting & Load Shedding`)، أتمتة الحاويات وبوابات الجودة (`CI/CD & Docker`)، اختبارات التحمل واتفاقيات مستوى الخدمة (`SLOs`)، حوكمة التكلفة (`AI FinOps`)، والاستجابة السريعة للحوادث وتحويلها لاختبارات دائمة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **15** | [المعمارية وقابلية التوسع — **Architecture and scalability**](15-architecture-and-scalability/README.md) | Colab Notebook | [`scalability_simulator.py`](15-architecture-and-scalability/examples/scalability_simulator.py) · [`tests/`](15-architecture-and-scalability/tests/test_scalability_checkpoint.py) |
| **16** | [التكامل والتسليم المستمر والحاويات — **CI/CD and containers**](16-cicd-and-containers/README.md) | Colab Notebook (`local_docker`) | [`Dockerfile`](16-cicd-and-containers/examples/Dockerfile) · [`app.py`](16-cicd-and-containers/examples/app.py) · [`ci_gate_check.py`](16-cicd-and-containers/examples/ci_gate_check.py) |
| **17** | [الاعتمادية واختبارات التحمل — **Reliability and load testing**](17-reliability-and-load-testing/README.md) | Colab Notebook | [`load_and_slo_tester.py`](17-reliability-and-load-testing/examples/load_and_slo_tester.py) · [`locustfile.reference.py`](17-reliability-and-load-testing/examples/locustfile.reference.py) |
| **18** | [الحوكمة وتحسين التكلفة — **Governance and cost optimization**](18-governance-and-cost-optimization/README.md) | Case Study Worksheet | [`worksheet.md`](18-governance-and-cost-optimization/worksheet.md) · [`finops_cost_model.py`](18-governance-and-cost-optimization/examples/finops_cost_model.py) · [`tests/`](18-governance-and-cost-optimization/tests/test_finops_governance_checkpoint.py) |
| **19** | [التقييم الإنتاجي والاستجابة للحوادث — **Production evaluation and incident response**](19-production-evaluation-and-incident-response/README.md) | Colab Notebook | [`incident_monitor_and_runbook.py`](19-production-evaluation-and-incident-response/examples/incident_monitor_and_runbook.py) · [`tests/`](19-production-evaluation-and-incident-response/tests/test_incident_response_checkpoint.py) |
| **🏁** | [**مشروع المستوى: خدمة ذكاء اصطناعي جاهزة للإنتاج مع مراقبة — Production-ready AI service with monitoring**](project-production-ai-service-monitoring/README.md) | Capstone Project (`local_docker`) | [`starter/app.py`](project-production-ai-service-monitoring/starter/app.py) · [`starter/Dockerfile`](project-production-ai-service-monitoring/starter/Dockerfile) · [`tests/`](project-production-ai-service-monitoring/tests/test_capstone.py) |

---

[🗺️ العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 15 ➡️](15-architecture-and-scalability/README.md)
