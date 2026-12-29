[المحطة السابقة: تقسيم البيانات ومنع تسرّب البيانات](../02-dataset-splits-and-leakage/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الانحدار والتصنيف](../04-regression-and-classification/README.md)

---

# المحطة 03 — `Preprocessing & feature engineering` | المعالجة المسبقة وهندسة الخصائص

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/03-preprocessing-and-feature-engineering/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/03-preprocessing-and-feature-engineering/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` آليات الغياب `MCAR/MAR/MNAR` والترميز الهدف العابر للطيات و`RobustScaler` والمنحنيات الدورية + `45 د` تشغيل تجارب `ColumnTransformer` والرسوم المدمجة + `35 د` تحدي `# TODO` لترميز يوم الأسبوع الدوري + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 02 — تقسيم البيانات ومنع تسرّب البيانات](../02-dataset-splits-and-leakage/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/feature_pipeline_transformers.py`](examples/feature_pipeline_transformers.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_preprocessing_checkpoint.py`](tests/test_preprocessing_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

البيانات الجدولية الواقعية لا تأتي نظيفةً ولا أحادية النوع أبداً؛ فهي تجمع في جدول واحد مبالغ مالية ملتوية تحتوي قيماً شاذة ضخمة (`Outliers`)، وأعمدة مفقودة وفق آليات متباينة (`MCAR` و`MAR` و`MNAR`) حيث يحمل الغياب نفسه إشارة مخاطرة قوية، ومعرّفات فئوية عالية التعددية (`High-Cardinality`) تظهر فيها قيم جديدة تماماً في الإنتاج، وساعات يومية دائرية تتصل فيها الساعة `23:59` مباشرةً بالساعة `00:00`.

استخدام أمثلة مصغّرة من `4` صفوف أو تطبيق **ترميز هدف ساذج داخل نفس الطية (`In-Fold Target Encoding`)** يخدع النموذج بفرط تخصيص حاد على الفئات النادرة ويُفشله على بيانات التحقق. تؤسس هذه المحطة لبناء خط معالجة إنتاجي متكامل عبر `ColumnTransformer` و`Pipeline` في `scikit-learn` على بيانات معاملات مالية مختلطة (`960` صفاً).

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- تشخيص آليات القيم المفقودة الثلاث (`MCAR` و`MAR` و`MNAR`) وإثبات أن `SimpleImputer(strategy="median", add_indicator=True)` ينقذ إشارة الغياب في حالة `MNAR` (قفزة `ROC-AUC` بحوالي `+0.20`).
- مقارنة **الترميز الهدف العابر للطيات (`sklearn.preprocessing.TargetEncoder` مع `StratifiedKFold(n_splits=5)`)** ضد الترميز الساذج داخل الطية، وكشف تقلّص فجوة فرط التخصيص من `~0.29` إلى `~0.02` مع ارتفاع دقة التحقق بمقدار `+0.18`.
- مقارنة مقاومة القيم الشاذة بين `RobustScaler` و`StandardScaler` (حفاظ `RobustScaler` على تشتت الطبيعيين أفضل بأكثر من `60x` عند وجود معاملات شاذة ضخمة).
- بناء تمثيل دوري سلس للساعات عبر **`SplineTransformer(n_knots=6, degree=3, extrapolation="periodic")`** وإثبات تفوقه على الساعة الخطية الخام وعلى `sin/cos` ذي التوافقية الواحدة عند وجود ذروات متعددة حول منتصف الليل.
- تغليف محوّل نسب مجال آمن (`DomainRatioTransformer`) مع جميع الفروع داخل `ColumnTransformer` واحد يتعامل مع الفئات غير المرئية وصفوف `NaN` الكاملة بصفر أعطال، واجتياز [`tests/test_preprocessing_checkpoint.py`](tests/test_preprocessing_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **معالجة القيم المفقودة الرقمية** | **`SimpleImputer(strategy="median", add_indicator=True)`** للنماذج الخطية والعصبية | مع أشجار التعزيز الحديثة (`LightGBM`/`HistGradientBoosting`) اترك `NaN` أصلياً لأن الشجرة تتعلم فرع الغياب تلقائياً | تعويض المتوسط دون مؤشر غياب على عمود `MNAR` مما يمحو إشارة المخاطرة |
| **توحيد قياس الأعمدة المالية الملتوية** | **`RobustScaler`** (أو `log1p` ثم `RobustScaler`) لمقاومة القيم الشاذة | استخدم `StandardScaler` فقط على ميزات متماثلة تقريباً خالية من ذيول متطرفة | تطبيق `StandardScaler` مباشرةً على عمود يحتوي `3%` قيماً شاذة مما يضغط `97%` من البيانات قرب الصفر |
| **ترميز الفئات عالية التعددية (`> 15` فئة)** | **`TargetEncoder(cv=StratifiedKFold(5), smooth="auto")`** مدمجاً داخل `Pipeline` | للفئات منخفضة التعددية (`<= 15`) استخدم `OneHotEncoder(handle_unknown="ignore")` | حساب متوسط الهدف لكل فئة على كامل التدريب بدون تقاطع طيات (`In-Fold Leakage`) |
| **تمثيل الزمن الدوري (الساعات والأيام والشهور)** | **`SplineTransformer(..., extrapolation="periodic")`** للنماذج الخطية والتصنيفية | يكفي `sin/cos` فقط إذا كان النمط اليومي أحادي الذروة ومتماثلاً تماماً كدالة جيبية | تمرير الساعة `0..23` كرقم خطي خام يفصل الساعة `23:55` عن `00:05` |

> **متى لا تستخدم `TargetEncoder` أو `StandardScaler`؟**
> لا تستخدم `TargetEncoder` مع أعمدة معرّفات فريدة تماماً (مثل رقم الفاتورة أو `UUID` حيث يظهر كل معرّف مرةً واحدة)، ولا تطبّقه خارج `Pipeline`؛ لأن ذلك يسرّب الهدف فوراً. كما لا تحتاج إلى `StandardScaler` أو `RobustScaler` إطلاقاً عند استخدام نماذج الأشجار (`RandomForest` و`LightGBM` و`XGBoost`) لأنها ثابتة تحت التحويلات الرتيبة، بينما يصبح `RobustScaler` حاسماً للنماذج الخطية والانحدار اللوجستي والمسافات والشبكات العصبية.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["بيانات مختلطة (960 صفاً)"] --> CT["ColumnTransformer (fit على Train فقط)"]
    CT --> NUM["Numeric: Median Imputer + Indicator + RobustScaler"]
    CT --> RAT["Domain Ratios: log1p(spend) & utilization + RobustScaler"]
    CT --> HI["High-Card Cat: Cross-Fitted TargetEncoder (5-Fold OOF)"]
    CT --> LO["Low-Card Cat: OneHotEncoder (handle_unknown=ignore)"]
    CT --> CYC["Cyclical Hour: Periodic SplineTransformer [0, 24]"]
    NUM & RAT & HI & LO & CYC --> CLF["LogisticRegression Classifier"]
```

### 1. الترميز الهدف البايزي المنعّم العابر للطيات (`Empirical-Bayes Target Encoding`)

بدلاً من المتوسط الخام غير المستقر للفئات النادرة، ينعّم الترميز الهدف تقدير كل فئة $c$ نحو المتوسط العام $\bar{y}$ باستخدام معامل التنعيم $m > 0$:

$$\hat{y}_c = \frac{n_c \, \bar{y}_c + m \, \bar{y}}{n_c + m}$$

حيث $n_c$ عدد مشاهدات الفئة $c$ و$\bar{y}_c$ متوسط الهدف داخلها؛ وعندما يكون $n_c$ صغيراً ينسحب التقدير تلقائياً نحو $\bar{y}$، وعند ظهور فئة غير مرئية في الاختبار ($n_c = 0$) يرجع الترميز بأمان إلى $\bar{y}$. ولإغلاق **تسرّب الهدف داخل الطية**، يحسب `TargetEncoder` في `scikit-learn` قيمة كل صف تدريبي أثناء `fit_transform` من **الطيات الأربع الأخرى فقط (`Out-of-Fold Cross-Fitting`)** فلا يرى الصف هدفه أبداً!

### 2. مقاومة القيم الشاذة عبر `RobustScaler` (الوسيط والمدى الربيعي `IQR`)

يستبدل `RobustScaler` المتوسط والانحراف المعياري الحساسَين جداً للقيم المتطرفة بالوسيط $Q_2$ والمدى الربيعي $\text{IQR} = Q_3 - Q_1$:

$$x_{\text{robust}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$$

وهكذا يبقى تشتت `95%` من المعاملات الطبيعية سليماً قريباً من `1.0` حتى لو وُجدت معاملات شاذة بقيمة `100,000` ريال، بينما يضغط `StandardScaler` المعاملات الطبيعية إلى نطاق `~0.015`.

### 3. حدس دوال الأساس الدورية (`Periodic B-Splines`)

بدلاً من تقييد النموذج بموجة جيبية واحدة (`sin/cos`)، يولّد `SplineTransformer(extrapolation="periodic")` دوال أساس متعددة الحدود سلسة ومحدودة الدعم عبر العقد $[0, 24]$ مع فرض شرط الاستمرارية الدورية عند منتصف الليل:

$$B_k(0) = B_k(24), \qquad B_k'(0) = B_k'(24)$$

مما يمكّن حتى نموذجاً خطياً بسيطاً من التقاط ذروة منتصف الليل وذروة الظهيرة معاً دون أي قفزة اصطناعية بين `23:59` و`00:00`.

---

## 3. أعطال المعالجة المسبقة الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار الخدمة عند فئة نصية جديدة (`ValueError`)** | تعطل طلبات التنبؤ الحية بمجرد تسجيل متجر أو مدينة جديدة | استخدام `OneHotEncoder(handle_unknown="error")` الافتراضي | ضبط `handle_unknown="ignore"` أو `TargetEncoder` الذي يعود للمتوسط العام $\bar{y}$ |
| **2. فرط تخصيص خادع في `Target Encoding`** | `Train AUC = 0.93` و`Val AUC = 0.64` عند وجود عمود عالي التعددية | حساب ترميز الهدف داخل نفس الطية (`In-Fold`) قبل التدريب | استخدام `sklearn.preprocessing.TargetEncoder(cv=StratifiedKFold(5), smooth="auto")` |
| **3. فقدان إشارة الغياب في أعمدة `MNAR`** | هبوط `ROC-AUC` بنحو `-0.20` بعد تنظيف القيم المفقودة | تعويض الوسيط وحده دون تسجيل مؤشر الغياب | تفعيل `SimpleImputer(strategy="median", add_indicator=True)` |
| **4. سحق القيم الطبيعية بسبب `Outliers`** | تفشل المعاملات الخطية في التمييز بين العملاء الطبيعيين | تطبيق `StandardScaler` على توزيع ذي ذيل طويل شاذ | استخدام `RobustScaler` أو تحويل `log1p` قبل القياس داخل `Pipeline` |
| **5. القسمة على صفر أو تسرب `NaN` في نسب المجال** | ظهور `inf`/`NaN` وتعطل المصنّف عند وصول صف ناقص بالكامل | حساب `spend / limit` خارج `Pipeline` دون تعويض أو قص للحد الأدنى | بناء محوّل مخصص `DomainRatioTransformer` يتعلم وسطاء التدريب ويقص المقام عند `>= 1.0` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يعرض منحنيات الخطر اليومي الدورية لمحوّل `SplineTransformer` وفجوة التعميم بين `TargetEncoder` الساذج والعابر للطيات وإنقاذ إشارة `MNAR`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/feature_pipeline_transformers.py --out /tmp/sdc_t02_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_preprocessing_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Preprocessing Data User Guide](https://scikit-learn.org/stable/modules/preprocessing.html) — المرجع الرسمي للتحويلات العددية و`RobustScaler` والمنحنيات الأساس.
- [scikit-learn — Pipelines & ColumnTransformer (Compose)](https://scikit-learn.org/stable/modules/compose.html) — دليل دمج الفروع الرقمية والفئوية والزمنية في `ColumnTransformer` آمن من التسرّب.
- [scikit-learn — TargetEncoder Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) — التوثيق الرسمي للترميز الهدف العابر للطيات وتنعيم بايز التجريبي.
- [scikit-learn — Time-related Cyclical Feature Engineering (SplineTransformer)](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html) — مثال رسمي متكامل لمقارنة المنحنيات الدورية ضد `sin/cos` والترميز الخطي.
- [scikit-learn — Imputation of Missing Values](https://scikit-learn.org/stable/modules/impute.html) — دليل تعويض القيم المفقودة ومؤشرات الغياب (`MissingIndicator`).

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Scikit-learn Crash Course (Machine Learning Library for Python)](https://www.youtube.com/watch?v=0B5eIE_1vpU) *(EN — شرح عملي مركز لبناء خطوط `Pipeline` و`ColumnTransformer` والتقييس وهندسة الخصائص في `scikit-learn`)*.
- [Data School — How do I encode categorical features using scikit-learn?](https://www.youtube.com/watch?v=irHhDMbw3xo) *(EN — تطبيق خطوة بخطوة لدمج `ColumnTransformer` وترميز الفئات داخل `Pipeline` آمن)*.
- [freeCodeCamp.org — Data Analysis with Python](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN — معالجة البيانات الخام والقيم المفقودة في `NumPy` و`Pandas`)*.

---

[المحطة السابقة: تقسيم البيانات ومنع تسرّب البيانات](../02-dataset-splits-and-leakage/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الانحدار والتصنيف](../04-regression-and-classification/README.md)
