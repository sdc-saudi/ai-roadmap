<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 02 — تعلّم الآلة | Machine Learning

> بناء وتقييم وضبط نماذج تعلّم الآلة الخاضعة للإشراف وغير الخاضعة للإشراف، من صياغة المشكلة ومنع تسرب البيانات إلى الحوكمة والتحقق الإنتاجي.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + NumPy & Pandas + Math Spine (11–13)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + NumPy & Pandas + Math Spine (11–13)"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [صياغة المشكلة وسير عمل تعلّم الآلة — **Problem framing & ML workflow**](level-1-beginner/01-problem-framing-and-ml-workflow/README.md) | Colab Notebook | 90د | [Google for Developers — Introduction to Machine Learning Problem Framing](https://developers.google.com/machine-learning/problem-framing) · [Google for Developers — Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) · [scikit-learn — DummyClassifier Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/01-problem-framing-and-ml-workflow/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [تقسيم البيانات ومنع تسرّب البيانات — **Dataset splits and leakage**](level-1-beginner/02-dataset-splits-and-leakage/README.md) | Colab Notebook | 105د | [scikit-learn — Cross-validation & Splitting Guide](https://scikit-learn.org/stable/modules/cross_validation.html) · [scikit-learn — Common Pitfalls & Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html) · [scikit-learn — StratifiedGroupKFold Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) · [scikit-learn — TimeSeriesSplit Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/02-dataset-splits-and-leakage/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [المعالجة المسبقة وهندسة الخصائص — **Preprocessing & feature engineering**](level-1-beginner/03-preprocessing-and-feature-engineering/README.md) | Colab Notebook | 135د | [scikit-learn — Preprocessing Data User Guide](https://scikit-learn.org/stable/modules/preprocessing.html) · [scikit-learn — Pipelines & ColumnTransformer (Compose)](https://scikit-learn.org/stable/modules/compose.html) · [scikit-learn — TargetEncoder Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) · [scikit-learn — Time-related Cyclical Feature Engineering (SplineTransformer)](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/03-preprocessing-and-feature-engineering/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [الانحدار والتصنيف — **Regression and classification**](level-1-beginner/04-regression-and-classification/README.md) | Colab Notebook | 135د | [scikit-learn — Linear Models User Guide](https://scikit-learn.org/stable/modules/linear_model.html) · [scikit-learn — Lasso Path Visualization Example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_lasso_lars.html) · [Google ML Crash Course — Linear & Logistic Regression](https://developers.google.com/machine-learning/crash-course/linear-regression) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/04-regression-and-classification/notebook.ipynb) | ✅ Verified Lab (T1) |
| 05 | [مقاييس التقييم وخطوط الأساس — **Metrics and baselines**](level-1-beginner/05-metrics-and-baselines/README.md) | Colab Notebook | 105د | [scikit-learn — Metrics and Scoring User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) · [scikit-learn — Cost-Sensitive Learning & Threshold Tuning Example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html) · [scikit-learn — TunedThresholdClassifierCV Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) · [scikit-learn — DummyClassifier Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/05-metrics-and-baselines/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [نموذج تنبؤي بتقسيم آمن من التسرب — **Predictive model with leakage-safe split**](level-1-beginner/project-predictive-model-leakage-safe-split/README.md) (`8س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [نماذج الأشجار والتعزيز (Boosting) — **Tree ensembles and boosting**](level-2-intermediate/06-tree-ensembles-and-boosting/README.md) | Colab Notebook | 165د | [scikit-learn — Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/06-tree-ensembles-and-boosting/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 07 | [ضبط المعاملات الفائقة والتحقق المتقاطع — **Hyperparameter tuning and CV**](level-2-intermediate/07-hyperparameter-tuning-and-cv/README.md) | Colab Notebook | 135د | [scikit-learn — Tuning the Hyper-parameters of an Estimator](https://scikit-learn.org/stable/modules/grid_search.html) · [Stanford CS229 — Machine Learning Course Notes](https://cs229.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/07-hyperparameter-tuning-and-cv/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 08 | [التعلّم غير الخاضع للإشراف — **Unsupervised learning**](level-2-intermediate/08-unsupervised-learning/README.md) | Colab Notebook | 135د | [scikit-learn — Clustering](https://scikit-learn.org/stable/modules/clustering.html) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/08-unsupervised-learning/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 09 | [البيانات غير المتوازنة ومعايرة الاحتمالات — **Imbalanced data and calibration**](level-2-intermediate/09-imbalanced-data-and-calibration/README.md) | Colab Notebook | 135د | [scikit-learn — Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html) · [scikit-learn Official User Guide](https://scikit-learn.org/stable/user_guide.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/09-imbalanced-data-and-calibration/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 10 | [قابلية التفسير وتحليل الأخطاء — **Explainability and error analysis**](level-2-intermediate/10-explainability-and-error-analysis/README.md) | Colab Notebook | 135د | [Christoph Molnar — Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) · [Stanford CS229 — Machine Learning Course Notes](https://cs229.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/10-explainability-and-error-analysis/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [مقارنة معيارية لثلاثة نماذج مع الضبط — **Benchmark 3 models with tuning**](level-2-intermediate/project-benchmark-3-models-tuning/README.md) (`12س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [AWS Certified AI Practitioner (AIF-C01)](https://aws.amazon.com/certification/certified-ai-practitioner/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [السلاسل الزمنية والتنبؤ — **Time series and forecasting**](level-3-advanced/11-time-series-and-forecasting/README.md) | Colab Notebook | 165د | [scikit-learn — TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/11-time-series-and-forecasting/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 12 | [أنظمة التوصية — **Recommender systems**](level-3-advanced/12-recommender-systems/README.md) | Colab Notebook | 165د | [Google ML Crash Course — Recommendation Systems](https://developers.google.com/machine-learning/recommendation) · [Dive into Deep Learning — Recommender Systems](https://d2l.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/12-recommender-systems/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 13 | [كشف الشذوذ — **Anomaly detection**](level-3-advanced/13-anomaly-detection/README.md) | Colab Notebook | 135د | [scikit-learn — Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html) · [Stanford CS229 — Machine Learning Course Notes](https://cs229.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/13-anomaly-detection/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 14 | [مدخل إلى الاستدلال السببي — **Causal inference overview**](level-3-advanced/14-causal-inference-overview/README.md) | Colab Notebook | 165د | [Brady Neal — Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course) · [Python Causality Handbook — Matheus Facure](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/14-causal-inference-overview/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 15 | [المتانة والعدالة في النماذج — **Robustness and fairness**](level-3-advanced/15-robustness-and-fairness/README.md) | Colab Notebook | 135د | [Fairlearn Documentation — Fairness Metrics & Mitigations](https://fairlearn.org/main/user_guide/index.html) · [Interpretable Machine Learning — Christoph Molnar](https://christophm.github.io/interpretable-ml-book/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/15-robustness-and-fairness/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [مشروع معياري للتنبؤ أو التوصية — **Forecasting or recommendation benchmark**](level-3-advanced/project-forecasting-or-recommendation-benchmark/README.md) (`14س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [AWS Certified Machine Learning Engineer – Associate (MLA-C01)](https://aws.amazon.com/certification/certified-machine-learning-engineer-associate/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [تتبع التجارب وقابلية التكرار — **Experiment tracking and reproducibility**](level-4-professional/16-experiment-tracking-and-reproducibility/README.md) | Colab Notebook | 105د | [scikit-learn — Controlling Randomness](https://scikit-learn.org/stable/common_pitfalls.html#randomness) · [MLflow Official Docs — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/16-experiment-tracking-and-reproducibility/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 17 | [التدريب الفعّال وخطوط المعالجة — **Efficient training and pipelines**](level-4-professional/17-efficient-training-and-pipelines/README.md) | Colab Notebook | 135د | [scikit-learn — Pipelines and Composite Estimators](https://scikit-learn.org/stable/modules/compose.html) · [scikit-learn Official User Guide](https://scikit-learn.org/stable/user_guide.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/17-efficient-training-and-pipelines/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 18 | [حوكمة النماذج والتدقيق — **Model governance and audit**](level-4-professional/18-model-governance-and-audit/README.md) | Case Study Worksheet | 105د | [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) · [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) | Worksheet | 🔧 قيد الترقية (T3) |
| 19 | [التحقق من النماذج في بيئة الإنتاج — **Production model validation**](level-4-professional/19-production-model-validation/README.md) | Colab Notebook | 135د | [Evidently AI — Data Drift & ML Monitoring Guide](https://www.evidentlyai.com/ml-in-production/data-drift) · [Evidently AI — Drift & Production Validation Docs](https://docs.evidentlyai.com/introduction) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/19-production-model-validation/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 20 | [دراسة حالة شاملة لتعلّم الآلة — **End-to-end ML case study**](level-4-professional/20-end-to-end-ml-case-study/README.md) | Colab Notebook | 210د | [Google — Rules of Machine Learning (End-to-End Best Practices)](https://developers.google.com/machine-learning/guides/rules-of-ml) · [Made With ML — Production ML Systems Guide](https://madewithml.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/20-end-to-end-ml-case-study/notebook.ipynb) | 🔧 قيد الترقية (T2) |

> 🏁 **مشروع المستوى المحترف:** [حزمة تحقق قابلة للتكرار للنماذج — **Reproducible model validation package**](level-4-professional/project-reproducible-model-validation-package/README.md) (`20س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 03 — التعلّم العميق (Deep Learning)**](../03-deep-learning/README.md) — فهم وتطبيق الشبكات العصبية العميقة باستخدام PyTorch من الموترات والتفاضل التلقائي إلى المحولات (Transformers) والتدريب الموزع والاستدلال الفعّال.
- [**المسار 01 — هندسة الذكاء الاصطناعي (AI Engineering)**](../01-ai-engineering/README.md) — بناء أنظمة وتطبيقات ذكاء اصطناعي متكاملة من واجهات النماذج وخطوط الاسترجاع (RAG) إلى التقييم والمراقبة والتوسع الإنتاجي.
- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
