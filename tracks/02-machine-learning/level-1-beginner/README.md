[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتوسط](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المحطات:** `01` – `05` · **المشروع الختامي:** [`project-predictive-model-leakage-safe-split`](project-predictive-model-leakage-safe-split/README.md)

يرسّخ هذا المستوى القواعد الهندسية الصارمة لبناء نماذج تعلّم الآلة الموثوقة (`6/6 Tier 1`): صياغة المشكلة وعقد نقطة التنبؤ عبر `Pydantic v2` وخط الأساس `DummyClassifier`، تقسيم البيانات دون تسرّب (`StratifiedGroupKFold` و`PurgedEmbargoedTimeSeriesSplit` وفجوة الحظر الصارمة)، بناء خطوط `ColumnTransformer` بمؤشرات `MNAR` و`TargetEncoder` العابر للطيات و`RobustScaler` والمنحنيات الدورية `SplineTransformer`، الانحدار المنتظم (`Ridge` و`Lasso` و`ElasticNet`) والتصنيف متعدد الفئات `Softmax` وفحص تباين البواقي، واختيار مقاييس التقييم الصادقة (`PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier` و`MCC`) وضبط عتبة مصفوفة التكلفة على التحقق، وانتهاءً بمشروع ختامي معياري كامل (`leakage_safe_pkg`).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [صياغة المشكلة وسير عمل تعلّم الآلة — **Problem framing & ML workflow**](01-problem-framing-and-ml-workflow/README.md) | Colab Notebook (`Tier 1`) | [`ml_workflow_framing.py`](01-problem-framing-and-ml-workflow/examples/ml_workflow_framing.py) |
| **02** | [تقسيم البيانات ومنع تسرّب البيانات — **Dataset splits and leakage**](02-dataset-splits-and-leakage/README.md) | Colab Notebook (`Tier 1`) | [`leakage_safe_splitter.py`](02-dataset-splits-and-leakage/examples/leakage_safe_splitter.py) |
| **03** | [المعالجة المسبقة وهندسة الخصائص — **Preprocessing & feature engineering**](03-preprocessing-and-feature-engineering/README.md) | Colab Notebook (`Tier 1`) | [`feature_pipeline_transformers.py`](03-preprocessing-and-feature-engineering/examples/feature_pipeline_transformers.py) |
| **04** | [الانحدار والتصنيف — **Regression and classification**](04-regression-and-classification/README.md) | Colab Notebook (`Tier 1`) | [`linear_and_logistic_gd.py`](04-regression-and-classification/examples/linear_and_logistic_gd.py) |
| **05** | [مقاييس التقييم وخطوط الأساس — **Metrics and baselines**](05-metrics-and-baselines/README.md) | Colab Notebook (`Tier 1`) | [`metrics_and_baselines.py`](05-metrics-and-baselines/examples/metrics_and_baselines.py) |
| **المشروع** | [**مشروع المستوى: نموذج تنبؤي بتقسيم آمن من التسرب — Predictive model with leakage-safe split**](project-predictive-model-leakage-safe-split/README.md) | Capstone Project (`Tier 1`) | [`starter/run_capstone.py`](project-predictive-model-leakage-safe-split/starter/run_capstone.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-problem-framing-and-ml-workflow/README.md)
