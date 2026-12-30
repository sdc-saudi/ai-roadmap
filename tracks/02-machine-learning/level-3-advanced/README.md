[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتوسط](../level-2-intermediate/README.md) · [المستوى المحترف](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المحطات:** `10b` – `15` · **المشروع الختامي:** [`project-forecasting-or-recommendation-benchmark`](project-forecasting-or-recommendation-benchmark/README.md)

يتناول هذا المستوى المسائل التخصصية المتقدمة وأبعاد الموثوقية الهندسية: تقدير عدم اليقين المضمون بالتنبؤ التوافقي (`Split Conformal` و`CQR` و`APS/LAC` وموندريان الشرائحي)، التنبؤ متعدد السلاسل عبر `Global LightGBM` والتحقق المتدحرج عبر الزمن بمقياس `Hyndman MASE` الحقيقي، أنظمة التوصية ذات المرحلتين (`Sparse Item-CF` و`Implicit ALS` ثم `LGBMRanker`)، كشف الشذوذ بتقسيم الحداثة الصارم (`IsolationForest` و`LOF` و`EllipticEnvelope` وكاشف البواقي السياقية `LightGBM` بميزانية إنذار كاذب)، التعلّم الآلي السببي الحديث (`AIPW` و`Cross-Fitted DML` و`CATE/Uplift` و`Qini` وفحوص التفنيد)، وتدقيق وتخفيف العدالة عبر `Fairlearn` (`MetricFrame` و`ThresholdOptimizer`) مع حزمة إجهاد المتانة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **10b** | [تقدير عدم اليقين والتنبؤ التوافقي — **Uncertainty quantification & conformal prediction**](10b-uncertainty-and-conformal-prediction/README.md) | Colab Notebook | [`conformal_prediction_lab.py`](10b-uncertainty-and-conformal-prediction/examples/conformal_prediction_lab.py) |
| **11** | [السلاسل الزمنية والتنبؤ — **Time series and forecasting**](11-time-series-and-forecasting/README.md) | Colab Notebook | [`timeseries_forecasting.py`](11-time-series-and-forecasting/examples/timeseries_forecasting.py) |
| **12** | [أنظمة التوصية — **Recommender systems**](12-recommender-systems/README.md) | Colab Notebook | [`recommender_cf_mf.py`](12-recommender-systems/examples/recommender_cf_mf.py) |
| **13** | [كشف الشذوذ — **Anomaly detection**](13-anomaly-detection/README.md) | Colab Notebook | [`anomaly_detectors.py`](13-anomaly-detection/examples/anomaly_detectors.py) |
| **14** | [مدخل إلى الاستدلال السببي — **Causal inference overview**](14-causal-inference-overview/README.md) | Colab Notebook | [`causal_ml_dml_uplift.py`](14-causal-inference-overview/examples/causal_ml_dml_uplift.py) |
| **15** | [المتانة والعدالة في النماذج — **Robustness and fairness**](15-robustness-and-fairness/README.md) | Colab Notebook | [`robustness_and_fairness.py`](15-robustness-and-fairness/examples/robustness_and_fairness.py) |
| **المشروع** | [**مشروع المستوى: مشروع معياري للتنبؤ أو التوصية — Forecasting or recommendation benchmark**](project-forecasting-or-recommendation-benchmark/README.md) | Capstone Project | [`starter/l3_benchmark_pkg/run_l3_benchmark.py`](project-forecasting-or-recommendation-benchmark/starter/l3_benchmark_pkg/run_l3_benchmark.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 10b](10b-uncertainty-and-conformal-prediction/README.md)
