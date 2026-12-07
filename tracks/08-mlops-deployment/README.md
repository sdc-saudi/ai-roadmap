<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 08 — النشر وعمليات التعلّم الآلي | MLOps & AI Deployment

> تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI و Docker و CI/CD ومراقبة الانحراف وعمليات LLMOps.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Git + Linux + model lifecycle` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات الأربعة

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Git + Linux + model lifecycle"] --> L1["المستوى 1: المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 01 | [أساسيات لينكس وسطر الأوامر للنشر — **Linux and CLI for deployment**](level-1-beginner/01-linux-and-cli-for-deployment/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/01-linux-and-cli-for-deployment/notebook.ipynb) | ✅ متاح |
| 02 | [بيئات بايثون وتحزيم الحزم — **Python environments and packaging**](level-1-beginner/02-python-environments-and-packaging/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/02-python-environments-and-packaging/notebook.ipynb) | ✅ متاح |
| 03 | [تقديم النماذج عبر REST و FastAPI — **REST serving and FastAPI**](level-1-beginner/03-rest-serving-and-fastapi/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/03-rest-serving-and-fastapi/notebook.ipynb) | ✅ متاح |
| 04 | [أساسيات الحاويات Docker — **Docker fundamentals**](level-1-beginner/04-docker-fundamentals/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/04-docker-fundamentals/notebook.ipynb) | ✅ متاح |
| 05 | [الاختبارات وقابلية التكرار — **Testing and reproducibility**](level-1-beginner/05-testing-and-reproducibility/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/05-testing-and-reproducibility/notebook.ipynb) | ✅ متاح |

> 🏁 **مشروع المستوى المبتدئ:** [واجهة برمجة لنموذج داخل حاوية Docker — **Dockerized model API**](level-1-beginner/project-dockerized-model-api/README.md)  
> 🎓 **الشهادة المقترحة:** [GitHub Foundations (GH-900)](https://learn.microsoft.com/en-us/credentials/certifications/github-foundations/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 06 | [تتبع التجارب البرمجية — **Experiment tracking**](level-2-intermediate/06-experiment-tracking/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/06-experiment-tracking/notebook.ipynb) | ✅ متاح |
| 07 | [إدارة إصدارات البيانات والنماذج — **Data and model versioning**](level-2-intermediate/07-data-and-model-versioning/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/07-data-and-model-versioning/notebook.ipynb) | ✅ متاح |
| 08 | [التكامل والتسليم المستمر لتعلّم الآلة — **CI/CD for ML**](level-2-intermediate/08-cicd-for-ml/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/08-cicd-for-ml/notebook.ipynb) | ✅ متاح |
| 09 | [سجل النماذج وخطوط التشغيل (Pipelines) — **Model registry and pipelines**](level-2-intermediate/09-model-registry-and-pipelines/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/09-model-registry-and-pipelines/notebook.ipynb) | ✅ متاح |
| 10 | [أساسيات النشر السحابي — **Cloud deployment basics**](level-2-intermediate/10-cloud-deployment-basics/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/10-cloud-deployment-basics/notebook.ipynb) | ✅ متاح |

> 🏁 **مشروع المستوى المتوسط:** [نشر آلي للنموذج عبر CI/CD — **CI/CD model deployment**](level-2-intermediate/project-cicd-model-deployment/README.md)  
> 🎓 **الشهادة المقترحة:** [AWS Certified Cloud Practitioner (Cloud Fundamentals)](https://aws.amazon.com/certification/certified-cloud-practitioner/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 11 | [التنسيق وإعادة التدريب المجدول — **Orchestration and scheduled retraining**](level-3-advanced/11-orchestration-and-scheduled-retraining/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/11-orchestration-and-scheduled-retraining/notebook.ipynb) | ✅ متاح |
| 12 | [المراقبة وكشف انحراف البيانات والنماذج (Drift) — **Monitoring and drift detection**](level-3-advanced/12-monitoring-and-drift-detection/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/12-monitoring-and-drift-detection/notebook.ipynb) | ✅ متاح |
| 13 | [مدخل إلى مخازن الخصائص (Feature Stores) — **Feature stores overview**](level-3-advanced/13-feature-stores-overview/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/13-feature-stores-overview/notebook.ipynb) | ✅ متاح |
| 14 | [الأمن وإدارة الأسرار والمفاتيح — **Security and secrets management**](level-3-advanced/14-security-and-secrets-management/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/14-security-and-secrets-management/notebook.ipynb) | ✅ متاح |
| 15 | [عمليات النماذج اللغوية (LLMOps) ومراقبة الاستدلال — **LLMOps and inference observability**](level-3-advanced/15-llmops-and-inference-observability/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/15-llmops-and-inference-observability/notebook.ipynb) | ✅ متاح |

> 🏁 **مشروع المستوى المتقدم:** [نظام مراقبة وتنبيهات انحراف النماذج — **Monitoring and drift alerts**](level-3-advanced/project-monitoring-and-drift-alerts/README.md)  
> 🎓 **الشهادة المقترحة:** [Microsoft AI-300 / Databricks Certified ML Associate](https://www.databricks.com/learn/certification/machine-learning-associate) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 16 | [التقديم القابل للتوسع والتوسع التلقائي — **Scalable serving and autoscaling**](level-4-professional/16-scalable-serving-and-autoscaling/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/16-scalable-serving-and-autoscaling/notebook.ipynb) | ✅ متاح |
| 17 | [الاعتمادية والتعافي من الكوارث — **Reliability and disaster recovery**](level-4-professional/17-reliability-and-disaster-recovery/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/17-reliability-and-disaster-recovery/notebook.ipynb) | ✅ متاح |
| 18 | [تحسين التكلفة والأداء — **Cost and performance optimization**](level-4-professional/18-cost-and-performance-optimization/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/notebook.ipynb) | ✅ متاح |
| 19 | [الحوكمة وبوابات الإطلاق الإنتاجي — **Governance and release gates**](level-4-professional/19-governance-and-release-gates/README.md) | Case Study Worksheet | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | Worksheet | ✅ متاح |
| 20 | [مشروع منصة تعلّم آلي إنتاجية متكاملة — **Production ML platform project**](level-4-professional/20-production-ml-platform-project/README.md) | Colab Notebook | [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/20-production-ml-platform-project/notebook.ipynb) | ✅ متاح |

> 🏁 **مشروع المستوى المحترف:** [منصة قابلة للتوسع لتقديم النماذج — **Scalable model serving platform**](level-4-professional/project-scalable-model-serving-platform/README.md)  
> 🎓 **الشهادة المقترحة:** [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 01 — هندسة الذكاء الاصطناعي (AI Engineering)**](../01-ai-engineering/README.md) — بناء أنظمة وتطبيقات ذكاء اصطناعي متكاملة من واجهات النماذج وخطوط الاسترجاع (RAG) إلى التقييم والمراقبة والتوسع الإنتاجي.
