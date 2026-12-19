<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 08 — النشر وعمليات التعلّم الآلي | MLOps & AI Deployment

> تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Git + Linux + APIs` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Git + Linux + APIs"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [أساسيات لينكس وسطر الأوامر للنشر — **Linux and CLI for deployment**](level-1-beginner/01-linux-and-cli-for-deployment/README.md) | Colab Notebook | 105د | [MIT — The Missing Semester: Shell Tools and Scripting](https://missing.csail.mit.edu/2020/shell-tools/) · [Made With ML — Production ML Systems](https://madewithml.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/01-linux-and-cli-for-deployment/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 02 | [بيئات بايثون وتحزيم الحزم — **Python environments and packaging**](level-1-beginner/02-python-environments-and-packaging/README.md) | Colab Notebook | 105د | [Python Packaging User Guide — Packaging Python Projects](https://packaging.python.org/en/latest/tutorials/packaging-projects/) · [uv — Modern Python Environment & Packaging Docs](https://docs.astral.sh/uv/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/02-python-environments-and-packaging/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 03 | [تقديم النماذج عبر REST و FastAPI — **REST serving and FastAPI**](level-1-beginner/03-rest-serving-and-fastapi/README.md) | Colab Notebook | 165د | [FastAPI Official Documentation — First Steps & Request Body](https://fastapi.tiangolo.com/tutorial/first-steps/) · [FastAPI Official Tutorial](https://fastapi.tiangolo.com/tutorial/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/03-rest-serving-and-fastapi/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 04 | [أساسيات الحاويات Docker — **Docker fundamentals**](level-1-beginner/04-docker-fundamentals/README.md) | Colab Notebook | 165د | [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/build/building/best-practices/) · [Docker Learn — Official Container Guides](https://docs.docker.com/learn/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/04-docker-fundamentals/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 05 | [الاختبارات وقابلية التكرار — **Testing and reproducibility**](level-1-beginner/05-testing-and-reproducibility/README.md) | Colab Notebook | 135د | [Google Research — The ML Test Score Rubric](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) · [Made With ML — Testing & Reproducibility](https://madewithml.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/05-testing-and-reproducibility/notebook.ipynb) | 🔧 قيد الترقية (T2) |

> 🏁 **مشروع المستوى المبتدئ:** [واجهة برمجة لنموذج داخل حاوية Docker — **Dockerized model API**](level-1-beginner/project-dockerized-model-api/README.md) (`8س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [GitHub Foundations (GH-900)](https://learn.microsoft.com/en-us/credentials/certifications/github-foundations/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [تتبع التجارب البرمجية — **Experiment tracking**](level-2-intermediate/06-experiment-tracking/README.md) | Colab Notebook | 135د | [Python Docs — `sqlite3` DB-API 2.0 Interface](https://docs.python.org/3/library/sqlite3.html) · [MLflow Official Docs — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/06-experiment-tracking/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 07 | [إدارة إصدارات البيانات والنماذج — **Data and model versioning**](level-2-intermediate/07-data-and-model-versioning/README.md) | Colab Notebook | 135د | [DVC Official Docs — Versioning Data and Models](https://doc.dvc.org/example-scenarios/versioning-data-and-models) · [DVC Official Docs — Get Started](https://doc.dvc.org/start) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/07-data-and-model-versioning/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 08 | [التكامل والتسليم المستمر لتعلّم الآلة — **CI/CD for ML**](level-2-intermediate/08-cicd-for-ml/README.md) | Colab Notebook | 165د | [GitHub Actions Docs — Understanding GitHub Actions](https://docs.github.com/en/actions/get-started/understand-github-actions) · [Made With ML — MLOps Course (GitHub)](https://github.com/GokuMohandas/mlops-course) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/08-cicd-for-ml/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 09 | [سجل النماذج وخطوط التشغيل (Pipelines) — **Model registry and pipelines**](level-2-intermediate/09-model-registry-and-pipelines/README.md) | Colab Notebook | 135د | [Google Cloud Architecture — MLOps Continuous Delivery Pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) · [MLflow Official Docs — ML Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/09-model-registry-and-pipelines/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 10 | [أساسيات النشر السحابي — **Cloud deployment basics**](level-2-intermediate/10-cloud-deployment-basics/README.md) | Colab Notebook | 210د | [Kubernetes Docs — Deployments & Rolling Updates](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) · [Kubernetes Official Docs — Learn Kubernetes Basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/10-cloud-deployment-basics/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [نشر آلي للنموذج عبر CI/CD — **CI/CD model deployment**](level-2-intermediate/project-cicd-model-deployment/README.md) (`10س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [AWS Certified Cloud Practitioner (Cloud Fundamentals)](https://aws.amazon.com/certification/certified-cloud-practitioner/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [التنسيق وإعادة التدريب المجدول — **Orchestration and scheduled retraining**](level-3-advanced/11-orchestration-and-scheduled-retraining/README.md) | Colab Notebook | 210د | [Apache Airflow Documentation — DAGs & TaskFlow](https://airflow.apache.org/docs/) · [Made With ML — MLOps Course (GitHub)](https://github.com/GokuMohandas/mlops-course) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/11-orchestration-and-scheduled-retraining/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 12 | [المراقبة وكشف انحراف البيانات والنماذج (Drift) — **Monitoring and drift detection**](level-3-advanced/12-monitoring-and-drift-detection/README.md) | Colab Notebook | 165د | [Evidently AI — Data & Prediction Drift Guide](https://www.evidentlyai.com/ml-in-production/data-drift) · [Evidently AI — Data & Model Drift Documentation](https://docs.evidentlyai.com/introduction) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/12-monitoring-and-drift-detection/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 13 | [مدخل إلى مخازن الخصائص (Feature Stores) — **Feature stores overview**](level-3-advanced/13-feature-stores-overview/README.md) | Colab Notebook | 165د | [Tecton — What Is a Feature Store?](https://www.databricks.com/blog/what-is-a-feature-store) · [Feast Official Docs — Open-Source Feature Store](https://docs.feast.dev/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/13-feature-stores-overview/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 14 | [الأمن وإدارة الأسرار والمفاتيح — **Security and secrets management**](level-3-advanced/14-security-and-secrets-management/README.md) | Colab Notebook | 210د | [OWASP — Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) · [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/14-security-and-secrets-management/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 15 | [عمليات النماذج اللغوية (LLMOps) ومراقبة الاستدلال — **LLMOps and inference observability**](level-3-advanced/15-llmops-and-inference-observability/README.md) | Colab Notebook | 210د | [OpenTelemetry — Observability Primer (Traces & Metrics)](https://opentelemetry.io/docs/concepts/observability-primer/) · [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/15-llmops-and-inference-observability/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [نظام مراقبة وتنبيهات انحراف النماذج — **Monitoring and drift alerts**](level-3-advanced/project-monitoring-and-drift-alerts/README.md) (`10س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Microsoft AI-300 / Databricks Certified ML Associate](https://www.databricks.com/learn/certification/machine-learning-associate) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [التقديم القابل للتوسع والتوسع التلقائي — **Scalable serving and autoscaling**](level-4-professional/16-scalable-serving-and-autoscaling/README.md) | Colab Notebook | 210د | [Kubernetes — Horizontal Pod Autoscaling (HPA)](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) · [Kubernetes Official Docs — Learn Kubernetes Basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/16-scalable-serving-and-autoscaling/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 17 | [الاعتمادية والتعافي من الكوارث — **Reliability and disaster recovery**](level-4-professional/17-reliability-and-disaster-recovery/README.md) | Colab Notebook | 165د | [Google SRE Book — Embracing Risk & Error Budgets](https://sre.google/sre-book/embracing-risk/) · [Google Cloud Architecture — AI & ML Reliability](https://docs.cloud.google.com/architecture/ai-ml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/17-reliability-and-disaster-recovery/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 18 | [تحسين التكلفة والأداء — **Cost and performance optimization**](level-4-professional/18-cost-and-performance-optimization/README.md) | Colab Notebook | 210د | [Google Cloud Architecture Center — AI & ML Architecture Guides](https://docs.cloud.google.com/architecture/ai-ml) · [Google Cloud Architecture — MLOps Pipelines & Optimization](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [الحوكمة وبوابات الإطلاق الإنتاجي — **Governance and release gates**](level-4-professional/19-governance-and-release-gates/README.md) | Case Study Worksheet | 135د | [NIST — AI Risk Management Framework (AI RMF)](https://www.nist.gov/itl/ai-risk-management-framework) · [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) | Worksheet | 🔧 قيد الترقية (T3) |
| 20 | [مشروع منصة تعلّم آلي إنتاجية متكاملة — **Production ML platform project**](level-4-professional/20-production-ml-platform-project/README.md) | Colab Notebook | 5س | [Google Cloud — MLOps: Continuous Delivery and Automation Pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) · [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions-genai) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/20-production-ml-platform-project/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [منصة قابلة للتوسع لتقديم النماذج — **Scalable model serving platform**](level-4-professional/project-scalable-model-serving-platform/README.md) (`20س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- يمثّل هذا المسار المرحلة الإنتاجية الختامية لنشر وتشغيل أنظمة الذكاء الاصطناعي ومراقبتها في بيئة الإنتاج.
