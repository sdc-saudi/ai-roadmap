[المحطة السابقة: الانحدار والتصنيف](../04-regression-and-classification/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-predictive-model-leakage-safe-split/README.md) · [المحطة التالية: تجميع الأشجار والتعزيز](../../level-2-intermediate/06-tree-ensembles-and-boosting/README.md)

---

# المحطة 05 — `Metrics and baselines` | مقاييس التقييم وخطوط الأساس

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/05-metrics-and-baselines/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/05-metrics-and-baselines/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` مقاييس الاختلال `PR-AUC/MCC/LogLoss/Brier` ومصفوفة التكلفة + `35 د` مقارنة `DummyClassifier`/`DummyRegressor` مع نماذج الإنتاج وضبط العتبة $\tau^*$ على التحقق + `25 د` تحدي `# TODO` لحساب `wMAPE` والتكلفة المتوقعة + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 04 — الانحدار والتصنيف](../04-regression-and-classification/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/metrics_and_baselines.py`](examples/metrics_and_baselines.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_metrics_baselines_checkpoint.py`](tests/test_metrics_baselines_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في مسائل كشف الاحتيال والأعطال الحرجة والتشخيص الطبي لا تتجاوز نسبة الحالات الإيجابية `5%` من البيانات؛ وهنا يسقط كثير من المهندسين في فخّ مقياس الدقة (`Accuracy`): إذ يحقق **خط الأساس المرجعي البسيط (`DummyClassifier(strategy="most_frequent")`)** دقة تقارب `95%` دون أن يكتشف حالة احتيال واحدة (`Recall = 0` و`F1 = 0` و`MCC = 0`)! والخطأ الثاني الأكثر تكلفة في الإنتاج هو الإبقاء على عتبة القرار الافتراضية `0.50` بينما تكلف الحالة الفائتة (`FN`) أضعاف تكلفة الإنذار الكاذب (`FP`) بعشرين مرة، أو ضبط العتبة على مجموعة الاختبار مباشرةً مما يسرّب التقييم.

تؤسس هذه المحطة منظومة التقييم الصادقة المعتمدة في `scikit-learn`: مقارنة حتمية أمام خطوط الأساس المرجعية البسيطة (`DummyClassifier` و`DummyRegressor`) عبر المقاييس الخمسة الجوهرية للتصنيف (`PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier Score` و`MCC`) ومقاييس الانحدار المستقرة (`MAE` و`RMSE` و`wMAPE` و`R²`)، متبوعةً بضبط عتبة القرار المثلى $\tau^*$ وفق **مصفوفة تكلفة الأعمال (`Business Cost Matrix`)** على شريحة التحقق (`Validation`) وحدها وتقييم الوفورات المالية النهائية على شريحة الاختبار المغلقة (`Locked Test`).

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- كشف فخ `Accuracy ~ 95%` على بيانات احتيال غير متوازنة (`~5%` إيجابي من `1,200` صف) بمقارنة `DummyClassifier` (`most_frequent` و`stratified`) ضد `LogisticRegression` و`HistGradientBoostingClassifier` عبر `PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier Score` و`MCC`.
- تقييم `DummyRegressor` (`median` و`mean`) ضد خط `Ridge` بمقاييس `MAE` و`RMSE` و`wMAPE` المقاوم للقيم القريبة من الصفر و`R²`.
- تنفيذ **تحسين منحنى التكلفة المتوقّعة للأعمال** $E[\text{Cost}(\tau)] = C_{FP}\cdot\text{FP}(\tau) + C_{FN}\cdot\text{FN}(\tau)$، وضبط العتبة $\tau^*$ حصراً على شريحة التحقق (`Validation`) ثم إثبات الوفورات الحقيقية على شريحة الاختبار المغلقة (`Locked Test`) مقارنةً بكلٍّ من العتبة الافتراضية `0.50` وخط الأساس المرجعي البسيط.
- معاينة رسوم التشخيص المقارنة (`PR Curve` و`ROC Curve` ومنحنى التكلفة مقابل $\tau$) واجتياز [`tests/test_metrics_baselines_checkpoint.py`](tests/test_metrics_baselines_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **التصنيف غير المتوازن (`< 15%` إيجابي)** | **`PR-AUC` (`average_precision_score`) + `MCC` + `Brier/LogLoss`** | اعتمد `ROC-AUC` مع `Macro-F1` فقط عند توازن الفئات وتكافؤ تكلفة الخطأين | تقييم نموذج احتيال أو أعطال بمقياس `Accuracy` وحده أو تجاهل `DummyClassifier` |
| **اتخاذ القرار في الإنتاج (اختيار العتبة $\tau^*$)** | **تحسين مصفوفة التكلفة $E[\text{Cost}(\tau)]$ على `Validation` (أو `TunedThresholdClassifierCV`)** | استخدم عتبة بايز النظرية $\frac{C_{FP}}{C_{FP}+C_{FN}}$ فقط بعد التحقق من معايرة الاحتمالات (`Brier`/`Calibration`) | ترك العتبة عند `0.50` افتراضياً أو ضبط $\tau^*$ على شريحة الاختبار (`Test`) |
| **التحقق من معايرة الاحتمالات** | **`LogLoss` + `Brier Score`** جنباً إلى جنب مع الترتيب | إذا كنت تحتاج ترتيباً فقط دون احتمالات (مثل التوصية) ركّز على `PR-AUC` أو `NDCG` | قراءة `ROC-AUC` وحده كدليل على أن الاحتمال `0.80` يعني حقاً `80%` خطراً |
| **تقييم الانحدار بوجود قيم قرب الصفر أو شاذة** | **`MAE` + `wMAPE` + `RMSE` مقارنةً مع `DummyRegressor(median)`** | ركّز على `RMSE` عندما تكون الأخطاء الكبيرة مكلفة تربيعياً | استخدام `MAPE` القياسي على مبيعات أو طلب يومي قد يساوي صفراً فينفجر المقياس |

> **متى لا تستخدم `ROC-AUC` أو `Accuracy` كمقياس قرار وحيد؟**
> لا تجعل `ROC-AUC` أو `Accuracy` بوابة القبول الوحيدة في مسائل الاختلال الحاد (`<= 5%` إيجابي)؛ لأن العدد الضخم من الحالات السالبة الحقيقية (`TN`) يجعل معدل الإنذار الكاذب `FPR = FP / (FP + TN)` يبدو صغيراً جداً حتى عندما يكون نصف تنبيهات فريق المراجعة كاذباً! اعتمد `PR-AUC` و`MCC` والتكلفة المتوقّعة بالريال أو الدولار لربط أداء النموذج مباشرةً بقرار الأعمال.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["بيانات غير متوازنة (1200 صف، ~5% إيجابي)"] --> SPLIT["تقسيم ثلاثي طبقي (60% Train / 20% Val / 20% Locked Test)"]
    SPLIT --> FIT["تدريب DummyClassifier + Logistic + HistGB على Train فقط"]
    FIT --> TUNE["مسح العتبات على Validation لتقليل E[Cost(tau)] -> tau*"]
    TUNE --> EVAL["تقييم نهائي مقفل على Test (PR-AUC, MCC, LogLoss, Brier, Cost)"]
```

### 1. مصفوفة الالتباس (`Confusion Matrix`) ومعامل `MCC`

من خلايا **مصفوفة الالتباس** الأربع (`TP` و`FP` و`TN` و`FN`)، نقيس الدقة (`Precision`) والاسترجاع (`Recall`) ومعامل ارتباط ماثيوز (`Matthews Correlation Coefficient`) الذي لا يعطي درجة عالية إلا إذا تفوق النموذج في الخانات الأربع معاً:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

$$\text{MCC} = \frac{\text{TP}\cdot\text{TN} - \text{FP}\cdot\text{FN}}{\sqrt{(\text{TP}+\text{FP})(\text{TP}+\text{FN})(\text{TN}+\text{FP})(\text{TN}+\text{FN})}}$$

### 2. مقاييس جودة الاحتمالات (`LogLoss` و`Brier Score`)

بينما يقيس `PR-AUC` و`ROC-AUC` جودة الترتيب فقط، تعاقب قواعد التقييم السليمة (`Proper Scoring Rules`) الثقة الزائفة الخاطئة:

$$\text{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right], \qquad \text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i - y_i)^2$$

### 3. تحسين منحنى التكلفة المتوقّعة للأعمال (`Cost-Matrix Threshold Optimization`)

بتحديد تكلفة الإنذار الكاذب $C_{FP}$ وتكلفة تفويت الحالة الحقيقية $C_{FN}$ (مثلاً $C_{FP}=15$ ريالاً و$C_{FN}=300$ ريال)، نختار العتبة $\tau^*$ على شريحة التحقق (`Validation`) وحدها لتقليل التكلفة الكلية:

$$E[\text{Cost}(\tau)] = C_{FP}\cdot \text{FP}(\tau) + C_{FN}\cdot \text{FN}(\tau), \qquad \tau^* = \arg\min_{\tau \in (0, 1)} E[\text{Cost}_{\text{val}}(\tau)]$$

وبالنسبة لاحتمالات معايرة تماماً، تنص قاعدة قرار بايز على أن العتبة النظرية المثلى هي $\tau_{\text{Bayes}} = \frac{C_{FP}}{C_{FP} + C_{FN}} \approx 0.048$ — وهو ما يفسّر لماذا تسبّب العتبة الافتراضية `0.50` خسائر فادحة في مسائل الاحتيال والأعطال.

---

## 3. أعطال التقييم الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. الاحتفاء بدقة `95%` على بيانات مختلة** | نشر نموذج يتجاهل جميع حالات الاحتيال أو الأعطال (`Recall = 0`) | استخدام `Accuracy` دون مقارنة مع `DummyClassifier(most_frequent)` | اعتماد `PR-AUC` و`MCC` والتأكد من التفوق الصريح على خط الأساس المرجعي البسيط |
| **2. تفاؤل مضلل من `ROC-AUC = 0.92`** | إغراق فريق العمليات بإنذارات كاذبة رغم ارتفاع `ROC-AUC` | إخفاء `TN` الضخمة لحجم `FP` في محور `FPR` | عرض `PR Curve` و`PR-AUC` بجانب `ROC-AUC` وقياس `Precision` عند `Recall` المستهدف |
| **3. تسرّب العتبة عند الضبط على `Test`** | تدهور الوفورات المالية فور النشر الفعلي في الإنتاج | مسح العتبات `tau` واختيار الأفضل باستخدام بيانات الاختبار | تقسيم ثلاثي (`Train / Validation / Locked Test`) وضبط $\tau^*$ على `Validation` حصراً |
| **4. الإبقاء على العتبة الافتراضية `0.50`** | فقدان آلاف الريالات بسبب تفويت حالات احتيال باهظة (`FN`) | تجاهل عدم تماثل تكلفة الأخطاء ($C_{FN} \gg C_{FP}$) | تعريف `CostMatrixContract` وضبط $\tau^*$ وفق منحنى $E[\text{Cost}(\tau)]$ |
| **5. انفجار `MAPE` إلى ما لا نهاية** | تعطل تقارير متابعة نماذج الطلب اليومي عند أيام الصفر | القسمة على `y_true = 0` داخل صيغة `MAPE` | استبدال `MAPE` بمقياس `wMAPE` ($\frac{\sum \lvert y - \hat{y} \rvert}{\sum \lvert y \rvert}$) مع `MAE` و`RMSE` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يقارن `PR Curve` و`ROC Curve` ومنحنى التكلفة المتوقّعة مقابل العتبة $\tau$، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/metrics_and_baselines.py --out /tmp/sdc_t02_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_metrics_baselines_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Metrics and Scoring User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) — المرجع الرسمي لمقاييس `PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier` و`MCC` ومقاييس الانحدار.
- [scikit-learn — Cost-Sensitive Learning & Threshold Tuning Example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html) — مثال عملي رسمي لضبط عتبة القرار وفق مصفوفة تكلفة الأعمال.
- [scikit-learn — TunedThresholdClassifierCV Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) — توثيق الأداة الرسمية لتحسين العتبات عبر التحقق المتقاطع دون تسرب.
- [scikit-learn — DummyClassifier Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) — توثيق خطوط الأساس المرجعية البسيطة (`most_frequent` و`stratified`).
- [Google ML Crash Course — Classification Metrics](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) — شرح بصري لمصفوفة الالتباس وعتبة التصنيف ومنحنى `ROC`.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN — قراءة مصفوفة الالتباس وحساب الدقة والاسترجاع و`F1`)*.
- [StatQuest — ROC and AUC, Clearly Explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(EN — فهم منحنى `ROC` ومقياس `AUC` ومقارنة النماذج بخط الأساس المرجعي البسيط)*.

---

[المحطة السابقة: الانحدار والتصنيف](../04-regression-and-classification/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-predictive-model-leakage-safe-split/README.md) · [المحطة التالية: تجميع الأشجار والتعزيز](../../level-2-intermediate/06-tree-ensembles-and-boosting/README.md)
