[المحطة السابقة: أنظمة التوصية](../12-recommender-systems/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاستدلال السببي والتعلّم الآلي السببي](../14-causal-inference-overview/README.md)

---

# المحطة 13 — `Anomaly detection` | كشف الشذوذ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/13-anomaly-detection/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` اشتقاق درجة عزل `Isolation Forest` ومعايرة ميزانية الإنذارات الكاذبة وتفريق الشذوذ النقطي عن السياقي + `45 د` مختبر تقسيم الحداثة الصارم `Train / Val / Test` ومقارنة `IsolationForest` و`LOF` و`EllipticEnvelope` و`Contextual Residual LightGBM` والهجيني + `30 د` تحدي المتعلّم `# TODO` لبناء معايرة عتبة ميزانية الإنذارات الكاذبة + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 12 — أنظمة التوصية](../12-recommender-systems/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/anomaly_detectors.py`](examples/anomaly_detectors.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_anomaly_detection_checkpoint.py`](tests/test_anomaly_detection_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تقع معظم أنظمة كشف الشذوذ الأولية في خطأين قاتلين في الإنتاج: أولهما **التدريب والتقييم على المجموعة نفسها (`Self-Fit / Self-Eval Leakage`)** مع ضبط عتبة التلوث (`Contamination`) بأثر رجعي على بيانات الاختبار، وثانيهما الاعتماد الحصري على كاشفات الشذوذ النقطي العام (`Global Outliers`) بينما تتخفّى أخطر حوادث المدفوعات والبنية التحتية في صورة **شذوذ سياقي (`Contextual Anomalies`)** تبدو كل قيمة فيه طبيعية تماماً على حدة، لكنها تخرق العلاقة المتوقعة مع الساعة ومستوى الحساب وحمل الطلبات!

تعالج هذه المحطة الخللين معاً عبر **تقسيم حداثة صارم (`Novelty Split`)** على بيانات قياسات تشغيلية واقعية (`2,200` صف بنسبة شذوذ إجمالية `~3.3%`):
- **`train` (`1,300` صف طبيعي خالص — `0` شواذ):** لتدريب نماذج خط الأساس دون تسرّب تسميات أو شواذ.
- **`val` (`450` صفاً موسومة — `18` شذوذاً عاماً + `18` شذوذاً سياقياً):** لمعايرة العتبة التشغيلية $\tau^*$ وحدها تحت **ميزانية إنذارات كاذبة صارمة (`Normal FPR <= 2%`)**.
- **`test` (`450` صفاً مقفلة — `18` شذوذاً عاماً + `18` شذوذاً سياقياً):** لتقييم غير متحيز عبر **`PR-AUC`** و**`Precision@25`** ومعدل الالتقاط المفصّل لكل من الشذوذ العام والسياقي.

وتقارن المحطة عملياً خمسة كاشفات حقيقية مدرّبة على `train` فقط:
1. **`IsolationForest(n_jobs=1)`:** يلتقط الشذوذ النقطي العام (`Global Recall ~72%`) لكنه يعجز عن الشذوذ السياقي غير الخطي (`Contextual Recall ~6%`).
2. **`LocalOutlierFactor(novelty=True, n_jobs=1)`:** يلتقط `100%` من القفزات العامة بالكثافة المحلية لكنه يفوّت غالبية الشذوذ السياقي (`~11%`) بسبب الأبعاد التشغيلية الخلفية.
3. **`EllipticEnvelope`:** يقدّر مسافة ماهالانوبيس المتينة (`Robust Mahalanobis`) فيحسّن رصد الشذوذ السياقي الخطي (`~78%`) لكنه يتأثر باللاخطية.
4. **كاشف البواقي السياقية (`Contextual Residual LGBMRegressor`):** يتنبأ بزمن الاستجابة المتوقع من السياق ثم يعاير البواقي بمقياس `MAD` خارج الطيّة (`5-Fold OOF`) فيقفز بالتقاط الشذوذ السياقي إلى `100%` (`PR-AUC ~0.79` مقابل `~0.49` في `IsolationForest`).
5. **الكاشف الهجيني (`Hybrid LOF + Contextual`):** يدمج الذيل المعيّر عند المئين `99` على البيانات الطبيعية فيحقق **`PR-AUC = 1.00`** و**`Precision@25 = 1.00`** والتقاط `100%` لكلا النمطين مع بقاء `Val FPR <= 1.5%` و`Test FPR <= 2.0%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مراقبة مؤشر رئيسي يعتمد على السياق (`Latency` أو `Tx Amount`)** | **كاشف البواقي السياقية (`LightGBM` / `CatBoost` + تقييس `OOF MAD`) مدمجاً مع كاشف عام** | استخدم `IsolationForest` وحده فقط في الفحص الاستكشافي الأولي السريع بلا هدف سياقي محدد | الاكتفاء بعتبات `Mean ± 3*Std` أو `IsolationForest` الخام أمام الشذوذ السياقي |
| **بيانات عالية الأبعاد بلا هدف صريح مع تدفقات جديدة** | **`IsolationForest` أو `LOF(novelty=True)` بعد تقييس صارم على `train` الطبيعي فقط** | استخدم `EllipticEnvelope` فقط عندما تكون الميزات قليلة وقريبة من التوزيع الطبيعي متعدد الأبعاد | تشغيل `LOF(novelty=False)` على بيانات الاختبار أو خلط بيانات الشواذ في مقياس `StandardScaler` |
| **ضبط عتبة التنبيهات التشغيلية (`Alerting`)** | **معايرة $\tau^*$ على شريحة `val` وفق ميزانية `Normal FPR` (مثل `<= 2%`) + تتبّع `PR-AUC` و`Precision@K`** | اربط العتبة بسعة فريق التحقيق اليومية (`Top-K` يومياً) عند وجود سقف بشري ثابت للمراجعة | اختيار العتبة على بيانات الاختبار أو استخدام `ROC-AUC` وحده عند ندرة الشواذ (`< 3%`) |
| **دمج إشارات متعددة المصادر (`Ensemble Fusion`)** | **تقييس الذيول على المئين `50` و`99` من `train` الطبيعي قبل أخذ الحد الأقصى أو المتوسط المرجّح** | استخدم أوزاناً متعلمة على `val` إذا توفّر حجم كافٍ من الحوادث الموسومة (`>= 100` حادثة) | جمع درجات خام بمقاييس مختلفة (مثل درجة `IF` في `[0, 1]` مع بواقي `z-score` قد تبلغ `20`) |

> **متى لا تستخدم كشف الشذوذ غير الخاضع للإشراف؟**
> لا تستخدم كشف الشذوذ غير الخاضع للإشراف (`IsolationForest` أو `LOF` أو `One-Class`) إذا كنت تملك أصلاً **مئات أو آلاف الأمثلة الموسومة لأنماط احتيال أو أعطال متكررة ومعروفة**؛ ففي هذه الحالة يتفوّق **التصنيف الخاضع للإشراف أو شبه الخاضع للإشراف (`LightGBM` + معايرة احتمالات + خسارة غير متوازنة من المحطة `09`)** بفارق هائل في `PR-AUC` وانخفاض الإنذارات الكاذبة! يُخصَّص كشف الشذوذ غير الخاضع للإشراف فقط لرصد **الأنماط المجهولة الجديدة (`Zero-Day / Novelty`)** أو كطبقة إضافية بجانب المصنّف الخاضع للإشراف، وليس بديلاً عنه.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["قياسات تشغيلية (2,200 صف: عام + سياقي)"] --> SPLIT["تقسيم حداثة صارم (Train طبيعي 0 شواذ / Val / Test)"]
    SPLIT --> GLOB["كاشفات عامة: IsolationForest · LOF(novelty) · EllipticEnvelope"]
    SPLIT --> CTX["كاشف سياقي: LightGBM Regressor + بواقي OOF MAD"]
    GLOB --> HYB["دمج هجيني بتقييس الذيل عند المئين 99 على Train"]
    CTX --> HYB
    HYB --> CAL["معايرة العتبة tau* على Val فقط (FPR <= 2%)"]
    CAL --> EVAL["تقييم مقفل على Test: PR-AUC · P@25 · Global vs Contextual"]
```

### 1. درجة الشذوذ في غابة العزل (`Isolation Forest Path-Length Score`)

تبني `Isolation Forest` أشجار عزل عشوائية تقسّم الفضاء حتى تُعزل كل نقطة. النقطة الشاذة النادرة تُعزل قرب الجذر بمتوسط طول مسار قصير $E(h(x))$ مقارنةً بمتوسط طول المسار في شجرة بحث ثنائية غير ناجحة لحجم العينة $n$:

$$c(n) = 2 H(n - 1) - \frac{2(n - 1)}{n}, \qquad H(k) \approx \ln(k) + \gamma$$

حيث $\gamma \approx 0.5772$ ثابت أويلر. وتُحسب درجة الشذوذ المقترنة في $[0, 1]$ بالصيغة:

$$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$

عندما يكون $E(h(x)) \ll c(n)$ تقترب $s(x, n) \to 1$ (شذوذ قوي)، وعندما يساوي $E(h(x)) \approx c(n)$ تقترب الدرجة من $0.5$ (نقطة طبيعية وسط التوزيع).

### 2. كاشف البواقي السياقية المقيّس خارج الطيّة (`OOF Standardized Contextual Residual`)

بدلاً من فحص هامش المتغير $y$ بمعزل عن سياقه $x_{\text{ctx}}$، ندرّب `LGBMRegressor` على خط الأساس الطبيعي وحده للتنبؤ بالقيمة المتوقعة $\hat{f}(x_{\text{ctx}})$، ونقدّر تشتّت البواقي الطبيعي عبر **التحقق المتقاطع خارج الطيّة (`5-Fold OOF`)** لتفادي انكماش المقام بسبب الإفراط في الملاءمة:

$$z_{\text{ctx}}(x_{\text{ctx}}, y) = \frac{\left|y - \hat{f}(x_{\text{ctx}}) - \tilde{r}_{\text{OOF}}\right|}{1.4826 \cdot \text{MAD}\!\left(r_{\text{OOF}}\right)}$$

### 3. معايرة العتبة التشغيلية تحت ميزانية الإنذارات الكاذبة (`Finite-Sample FPR Budget`)

لضمان ألا يتجاوز معدل الإنذار الكاذب على البيانات الطبيعية السقف المسموح به $\beta$ (مثل $\beta = 0.02$)، نختار العتبة $\tau^*$ حصراً من درجات العينات الطبيعية داخل شريحة `val` (`n_0` عينة) باستخدام الكمّي المصحّح للعينة المحدودة:

$$\tau^* = \text{Quantile}\!\left(\{s_i : i \in \mathcal{V}_{\text{normal}}\};\; \min\!\left(1,\; \frac{\lceil (n_0 + 1)(1 - \beta) \rceil}{n_0}\right)\right)$$

ثم نجمّد $\tau^*$ تماماً عند التقييم على شريحة `test` المقفلة.

---

## 3. أعطال كشف الشذوذ الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب التقييم الذاتي (`Self-Fit / Self-Eval`)** | درجات `PR-AUC` مبالغ فيها تنهار فور وصول بيانات الأسبوع التالي | تدريب الكاشف واختيار العتبة على المجموعة نفسها التي يُقيَّم عليها | عزل `train` الطبيعي الخالص عن `val` للمعايرة وعن `test` المقفلة |
| **2. عمى الشذوذ السياقي (`Contextual Blindness`)** | التقاط `> 90%` من القفزات المتطرفة مع `~5%` فقط من الشذوذ السياقي | الاعتماد على `IsolationForest` أو `LOF` دون نمذجة توقع المؤشر بدلالة السياق | إضافة كاشف بواقي سياقية (`LGBMRegressor`) ودمجه هجينياً بتقييس الذيل |
| **3. انكماش تشتّت البواقي داخل التدريب** | ارتفاع مفاجئ في الإنذارات الكاذبة (`Test FPR > 8%`) رغم معايرة `2%` | حساب `MAD` البواقي على تنبؤات التدريب بدلاً من تنبؤات خارج الطيّة (`OOF`) | حساب `MAD` البواقي عبر `5-Fold OOF` على خط الأساس الطبيعي |
| **4. إرهاق التنبيهات (`Alert Fatigue`)** | تجاهل فريق العمليات لوحة التنبيهات لارتفاع الإنذارات الكاذبة | غياب ميزانية `FPR` صريحة أو استخدام `contamination` تخميني ثابت | معايرة $\tau^*$ على `val` وفق ميزانية `FPR <= 2%` ومراقبة `Precision@K` يومياً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** لمنحنيات `Precision-Recall` ومقارنة الالتقاط العام مقابل السياقي ومنحنى ميزانية الإنذارات الكاذبة، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/anomaly_detectors.py --out /tmp/sdc_t02_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_anomaly_detection_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html) — المرجع العملي الشامل للفارق بين كشف الحداثة وكشف الشواذ ومقارنة `IsolationForest` و`LOF` و`EllipticEnvelope`.
- [scikit-learn API — IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) — التوثيق الرسمي لخوارزمية غابة العزل ومعادلة `score_samples`.
- [NIST Engineering Statistics Handbook — Outlier Detection](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) — المرجع الإحصائي المعتمد لمقياس `MAD` المقاوم للقيم المتطرفة.
- [LightGBM API — LGBMRegressor](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html) — التوثيق الرسمي لبناء نموذج البواقي السياقية غير الخطي.

### شروحات فيديو مختارة (YouTube)
- [RoboSathi — Isolation Forest (iForest) | Anomaly Detection | Explained with Example](https://www.youtube.com/watch?v=HWCGTUlNgzI) *(EN — شرح تفصيلي لمعادلة طول المسار $c(n)$ ودرجة الشذوذ في غابة العزل بمثال خطوة بخطوة)*.
- [A Data Odyssey — Explaining Anomalies with Isolation Forest and SHAP | Python Tutorial](https://www.youtube.com/watch?v=ucgR0E_LXCk) *(EN — تطبيق عملي بلغة بايثون لكشف الشذوذ وتفسير أسبابه التشغيلية)*.

---

[المحطة السابقة: أنظمة التوصية](../12-recommender-systems/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاستدلال السببي والتعلّم الآلي السببي](../14-causal-inference-overview/README.md)
