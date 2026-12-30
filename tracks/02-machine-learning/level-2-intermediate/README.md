[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المحطات:** `06` و`06b` و`07` – `10` (`6` محطات) · **المشروع الختامي:** [`project-benchmark-3-models-tuning`](project-benchmark-3-models-tuning/README.md)

ينتقل هذا المستوى إلى النماذج الجدولية الحديثة وضبطها المنهجي: مجمّعات الأشجار والتعزيز التدرجي من الدرجة الثانية (`Exact Newton GBDT & Random Forest`)، المحركات الجدولية الحديثة والنماذج التأسيسية (`LightGBM` الأصيل والقيود الرتيبة و`TabPFN v2 / TabICL`)، التحقق المتقاطع المتداخل وضبط `Optuna` متعدد الأهداف (`Nested CV & Pareto HPO`)، التعلّم غير الخاضع للإشراف (`SVD PCA` و`K-Means++` ضد `GMM` و`HDBSCAN/DBSCAN`)، معالجة اختلال الفئات ومعايرة الاحتمالات (`CalibratedClassifierCV` و`Brier Decomposition` و`TunedThresholdClassifierCV`)، وأدوات التفسير وتحليل الأخطاء (`Exact TreeSHAP` و`PDP/ICE` وتحليل الشرائح).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [نماذج الأشجار والتعزيز (`Boosting`) — **Tree ensembles and boosting**](06-tree-ensembles-and-boosting/README.md) | Colab Notebook | [`tree_ensembles_boosting.py`](06-tree-ensembles-and-boosting/examples/tree_ensembles_boosting.py) |
| **06b** | [تعلّم الآلة الجدولي الحديث (`GBDT` والنماذج التأسيسية) — **Modern tabular ML: GBDTs & foundation models**](06b-modern-tabular-ml-gbdt-and-foundation-models/README.md) | Colab Notebook | [`modern_tabular_playbook.py`](06b-modern-tabular-ml-gbdt-and-foundation-models/examples/modern_tabular_playbook.py) |
| **07** | [ضبط المعاملات الفائقة والتحقق المتقاطع — **Hyperparameter tuning and CV**](07-hyperparameter-tuning-and-cv/README.md) | Colab Notebook | [`cv_and_tuning.py`](07-hyperparameter-tuning-and-cv/examples/cv_and_tuning.py) |
| **08** | [التعلّم غير الخاضع للإشراف — **Unsupervised learning**](08-unsupervised-learning/README.md) | Colab Notebook | [`kmeans_pca_clustering.py`](08-unsupervised-learning/examples/kmeans_pca_clustering.py) |
| **09** | [البيانات غير المتوازنة ومعايرة الاحتمالات — **Imbalanced data and calibration**](09-imbalanced-data-and-calibration/README.md) | Colab Notebook | [`imbalanced_calibration.py`](09-imbalanced-data-and-calibration/examples/imbalanced_calibration.py) |
| **10** | [قابلية التفسير وتحليل الأخطاء — **Explainability and error analysis**](10-explainability-and-error-analysis/README.md) | Colab Notebook | [`explainability_error_analysis.py`](10-explainability-and-error-analysis/examples/explainability_error_analysis.py) |
| **المشروع** | [**مشروع المستوى: مقارنة معيارية لثلاثة نماذج مع الضبط — Benchmark 3 models with tuning**](project-benchmark-3-models-tuning/README.md) | Capstone Project | [`starter/benchmark_pkg/run_benchmark.py`](project-benchmark-3-models-tuning/starter/benchmark_pkg/run_benchmark.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-tree-ensembles-and-boosting/README.md)
