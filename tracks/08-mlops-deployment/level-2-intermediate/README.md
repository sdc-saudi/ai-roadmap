[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى التالي: المتقدم](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المحطات:** `06` – `10b` · **المشروع الختامي:** [`project-cicd-model-deployment`](project-cicd-model-deployment/README.md)

ينتقل هذا المستوى من حاوية النموذج المفردة إلى **منظومة `MLOps` مؤتمتة وقابلة للتدقيق**: تتبع التجارب والمقاييس في `MLflow 3.x`، وإصدار البيانات والنماذج ببصمات المحتوى و`safetensors`، وبناء بوابات `CI/CD` بمصادقة `OIDC` لمنع التراجع، وإدارة سجل النماذج بالأسماء المستعارة (`@champion` و`@challenger` و`@rollback`)، وتطبيق التسليم التدريجي (`Blue/Green` والتحديث التدريجي و`Shadow` و`Canary`)، ثم هندسة ملفات `Kubernetes` و`OpenTofu` لأحمال `GPU` الإنتاجية.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [تتبع تجارب التعلم الآلي — **Experiment tracking**](06-experiment-tracking/README.md) | Colab Notebook | [`experiment_tracker.py`](06-experiment-tracking/examples/experiment_tracker.py) |
| **07** | [إدارة إصدارات البيانات والنماذج — **Data and model versioning**](07-data-and-model-versioning/README.md) | Colab Notebook | [`content_version_store.py`](07-data-and-model-versioning/examples/content_version_store.py) |
| **08** | [التكامل والتسليم المستمر لتعلّم الآلة — **CI/CD for ML**](08-cicd-for-ml/README.md) | Hands-on Lab | [`ml_ci_runner.py`](08-cicd-for-ml/examples/ml_ci_runner.py) |
| **09** | [سجل النماذج وخطوط التشغيل (`Pipelines`) — **Model registry and pipelines**](09-model-registry-and-pipelines/README.md) | Colab Notebook | [`model_registry_pipeline.py`](09-model-registry-and-pipelines/examples/model_registry_pipeline.py) |
| **10** | [أساسيات النشر السحابي — **Cloud deployment basics**](10-cloud-deployment-basics/README.md) | Colab Notebook | [`cloud_deploy_sim.py`](10-cloud-deployment-basics/examples/cloud_deploy_sim.py) |
| **10b** | [البنية كشيفرة و`Kubernetes` لتعلّم الآلة — **IaC and Kubernetes for ML**](10b-iac-and-kubernetes-for-ml/README.md) | Hands-on Lab | [`k8s_iac_policy_audit.py`](10b-iac-and-kubernetes-for-ml/examples/k8s_iac_policy_audit.py) |
| **المشروع** | [**مشروع المستوى: نشر آلي للنموذج عبر `CI/CD` — CI/CD model deployment**](project-cicd-model-deployment/README.md) | Capstone Project | [`starter/deploy_pipeline.py`](project-cicd-model-deployment/starter/deploy_pipeline.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-experiment-tracking/README.md)
