[المحطة السابقة: المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مقاييس التقييم وخطوط الأساس](../05-metrics-and-baselines/README.md)

---

# المحطة 04 — `Regression and classification` | الانحدار والتصنيف

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/04-regression-and-classification/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/04-regression-and-classification/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` رياضيات التنظيم `Ridge/Lasso/ElasticNet` و`Softmax` والتحقق بالفروق المنتهية + `45 د` تشغيل مسار تناثر `Lasso` وتشخيص تباين البواقي + `35 د` تحدي `# TODO` لدالة `Softmax` المستقرة عددياً + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 03 — المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/linear_and_logistic_gd.py`](examples/linear_and_logistic_gd.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_regression_classification_checkpoint.py`](tests/test_regression_classification_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

النماذج الخطية واللوجستية المنتظمة هي خط الأساس التشغيلي الأسرع والأكثر قابلية للتدقيق والتفسير في أنظمة الإنتاج؛ لكنها تفشل بصمت عند ارتكاب ثلاثة أخطاء هندسية متكررة: تدريبها بدون توحيد القياس (`StandardScaler`) داخل `Pipeline` فتُعاقَب الميزات الصغيرة بشدة بينما تُعفى الميزات الكبيرة، أو تسجيل دالة خسارة لا تشمل حدّ التنظيم (`Regularization Penalty`) مما يعطي قراءة مضلّلة للتقارب، أو الاكتفاء بقيمة $R^2$ مرتفعة دون فحص **عدم تجانس تباين البواقي (`Heteroscedasticity`)** حيث تتضخم أخطاء التنبؤ عند القيم المرتفعة.

في هذه المحطة نجمع بين الصرامة الرياضية للنزول التدريجي المتجهي (`NumPy Vectorized GD` مع فحص `Finite-Difference Gradcheck` الدقيق) وبين خطوط إنتاج حقيقية في `scikit-learn` تشمل `Ridge` و`Lasso` و`ElasticNet` و`LogisticRegression` متعدد الفئات (`Softmax`).

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- تنفيذ `RidgeRegressionGD` و`LogisticRegressionL2GD` المتجهيّين عبر `NumPy` مع تتبّع **دالة الهدف المنتظمة الكاملة** في `loss_history`، والتحقق من صحة التدرجات التحليلية ضد الفروق المنتهية المركزية (`max_rel_err < 1e-6`).
- مقارنة خطوط `Pipeline(StandardScaler + Model)` لنماذج **`Ridge`** و**`Lasso`** و**`ElasticNet`** على بيانات تسعير سحابية تضم `5` ميزات حقيقية مترابطة و`10` ميزات ضوضاء بمقاييس متباينة، واستكشاف **مسار تناثر `Lasso` عبر $\alpha$** الذي يصفّر أوزان الضوضاء تماماً (`0.0`).
- بناء مصنّف **متعدد الفئات `Softmax LogisticRegression`** على `4` أنماط أحمال سحابية داخل `Pipeline` موحّد القياس والتحقق من معايرة الاحتمالات (`sum = 1.0`) و`Macro-F1 > 0.90`.
- إجراء **تشخيص البواقي وعدم تجانس التباين (`Homoscedastic` مقابل `Heteroscedastic`)** عبر مقارنة نسبة تباين البواقي بين الربع الأعلى والأدنى للقيم المتوقّعة (`Q4 / Q1 Variance Ratio`).
- اجتياز بوابة [`tests/test_regression_classification_checkpoint.py`](tests/test_regression_classification_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **الانحدار الخطي المنتظم مع ميزات مترابطة** | **`Ridge`** داخل `Pipeline` مع `StandardScaler` | اختر **`Lasso`** إذا أردت انتقاء ميزات تلقائياً وتصفير الضوضاء، أو **`ElasticNet`** عند وجود ميزات مترابطة مع ضوضاء كثيرة معاً | استخدام `LinearRegression` الخام غير المنتظم عند وجود ارتباط خطي متعدّد (`Multicollinearity`) |
| **التصنيف الثنائي ومتعدد الفئات الخطي** | **`LogisticRegression(solver="lbfgs", max_iter=500)`** داخل `Pipeline` مع `StandardScaler` | استخدم `saga` مع `l1_ratio` إذا احتجت نماذج تصنيف متناثرة عالية الأبعاد | تمرير ميزات بمقاييس خام (`[0.1..5000]`) إلى `LogisticRegression` فتتحيز عقوبة `L2` ضد الميزات الصغيرة |
| **التحقق من صحة تدرجات دالة خسارة مخصصة** | **فحص الفروق المنتهية المركزية (`Centered Gradcheck`)** قبل التدريب | للنماذج العميقة الكبيرة استخدم `torch.autograd.gradcheck` على دفعة مصغرة بدقة `float64` | افتراض صحة التدرج المشتق يدوياً أو تسجيل خسارة البيانات وحدها دون حدّ التنظيم |
| **تشخيص جودة الانحدار الإنتاجي** | **رسم البواقي مقابل القيم المتوقعة (`Residuals vs Fitted`)** وحساب نسبة تباين الأرباع | إذا ظهر شكل القمع (`Heteroscedasticity`) طبّق تحويل الهدف `log1p(y)` أو `HuberRegressor` أو `QuantileRegressor` | الاكتفاء بقيمة `R²` أو `RMSE` الإجمالية وإهمال انفجار خطأ التنبؤ في الشرائح العالية |

> **متى لا تستخدم النماذج الخطية واللوجستية؟**
> لا تعتمد على `Ridge` أو `Lasso` أو `LogisticRegression` وحدها عندما تكون العلاقة بين الميزات والهدف غير خطية بعمق أو تعتمد على تفاعلات معقّدة بين الأعمدة (مثل جداول تضم عشرات التفاعلات الشرطية أو القيم المفقودة المعقّدة) دون هندسة ميزات غير خطية مسبقة؛ في تلك الحالات استخدم أشجار التعزيز التدرّجي (`HistGradientBoosting` / `LightGBM` / `CatBoost`) في المستوى المتوسط، واحتفظ بالنموذج الخطي كمرجع تفسيري سريع.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["بيانات متعددة المقاييس (X)"] --> SC["StandardScaler (fit على Train فقط)"]
    SC --> REG["Ridge / Lasso / ElasticNet (انحدار منتظم)"]
    SC --> CLF["Multiclass Softmax LogisticRegression"]
    REG --> PATH["مسار التناثر (Lasso Path) + فحص البواقي"]
    CLF --> PROB["احتمالات معايرة عبر K فئة (sum = 1.0)"]
```

### 1. دوال الهدف المنتظمة للانحدار (`Ridge` و`Lasso` و`ElasticNet`)

لا يُعاقَب حدّ الانحياز $b$ في التنظيم؛ وتُضاف العقوبة مباشرةً إلى دالة الهدف التي يجب مراقبتها في `loss_history`:

$$\mathcal{L}_{\text{Ridge}}(w, b) = \frac{1}{n}\sum_{i=1}^{n}\left(x_i^\top w + b - y_i\right)^2 + \alpha \|w\|_2^2$$

$$\mathcal{L}_{\text{Lasso}}(w, b) = \frac{1}{2n}\sum_{i=1}^{n}\left(x_i^\top w + b - y_i\right)^2 + \alpha \|w\|_1$$

$$\mathcal{L}_{\text{ENet}}(w, b) = \frac{1}{2n}\sum_{i=1}^{n}\left(x_i^\top w + b - y_i\right)^2 + \alpha \rho \|w\|_1 + \frac{\alpha(1-\rho)}{2}\|w\|_2^2$$

هندسياً، تمتلك كرة المعيار $\|w\|_1 \le t$ زوايا حادّة على المحاور، لذا يدفع `Lasso` أوزان ميزات الضوضاء إلى **الصفر التام (`w_j = 0`)**، بينما يقلّص `Ridge` الأوزان بسلاسة نحو الصفر دون إعدامها، ويجمع `ElasticNet` بين انتقاء الميزات وتثبيت المجموعات المترابطة بمعامل المزج $\rho \in [0, 1]$.

### 2. التصنيف متعدد الفئات عبر `Softmax` والإنتروبيا المتقاطعة المنتظمة

لكل عينة $x_i$ وعدد فئات $K$، نحسب الدرجات الخطية $z_{i,k} = w_k^\top x_i + b_k$ ثم نحوّلها إلى توزيع احتمالي مستقر عددياً بطرح $m_i = \max_j z_{i,j}$:

$$P(y_i = k \mid x_i) = \frac{\exp(z_{i,k} - m_i)}{\sum_{j=1}^{K}\exp(z_{i,j} - m_i)}, \qquad \mathcal{L}_{\text{Softmax}}(W, b) = -\frac{1}{n}\sum_{i=1}^{n}\log P(y_i \mid x_i) + \frac{\lambda}{2}\|W\|_F^2$$

### 3. التحقق العددي من التدرج بالفروق المنتهية المركزية (`Centered Gradcheck`)

للتأكد من خلو التدرج التحليلي $\nabla_{w_j}\mathcal{L}$ من أي خطأ إشارة أو معامل تطبيع، نقارنه بالمشتقة العددية المركزية ذات خطأ بتر من الرتبة $\mathcal{O}(\varepsilon^2)$:

$$\frac{\partial \mathcal{L}}{\partial w_j} \approx \frac{\mathcal{L}(w + \varepsilon e_j, b) - \mathcal{L}(w - \varepsilon e_j, b)}{2\varepsilon}, \qquad \varepsilon = 10^{-6}$$

---

## 3. أعطال النماذج الخطية الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عقوبة تنظيم غير عادلة بين الميزات** | يصفّر `Lasso` ميزة حقيقية صغيرة النطاق ويُبقي ضوضاء بنطاق كبير | تطبيق `Ridge`/`Lasso`/`ElasticNet` دون `StandardScaler` داخل `Pipeline` | وضع `StandardScaler()` دائماً كخطوة أولى داخل `Pipeline` قبل النموذج الخطي |
| **2. منحنى خسارة خادع في `GD`** | تظهر `loss_history` ارتفاعاً مفاجئاً رغم صحة التحديث | تسجيل `MSE` أو `BCE` الخام فقط ونسيان جمع حدّ عقوبة `L2` في `loss_history` | تتبّع دالة الهدف المنتظمة الكاملة وفحص التدرجات عبر `centered_finite_difference_gradcheck` |
| **3. تذبذب أوزان `Lasso` عند الترابط الخطي** | يختار النموذج عشوائياً ميزة واحدة من زوج مترابط (`vCPU` و`RAM`) في كل تدريب | ضعف `L1` المنفرد أمام الميزات شديدة الترابط | التحول إلى `ElasticNet(l1_ratio=0.7)` أو `Ridge` لمشاركة الوزن باستقرار |
| **4. انفجار أخطاء التنبؤ في العقود الكبيرة** | دقة جيدة للمعاملات الصغيرة وأخطاء كارثية للعقود الضخمة | وجود عدم تجانس تباين (`Heteroscedasticity`) غير مرصود برسم البواقي | رسم `Residuals vs Fitted` وفحص نسبة تباين الأرباع وتطبيق `log1p(y)` أو `HuberRegressor` |
| **5. فيضان `exp(z)` في `Softmax`** | ظهور `NaN` أثناء التدريب أو الاستدلال عند درجات خطية كبيرة | حساب `np.exp(z)` مباشرةً دون طرح القيمة العظمى `max(z)` | تطبيق حيلة الاستقرار العددي بطرح `np.max(logits, axis=-1, keepdims=True)` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** لمسار تناثر معاملات `Lasso` وفحص تجانس البواقي، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/linear_and_logistic_gd.py --out /tmp/sdc_t02_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_regression_classification_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Linear Models User Guide](https://scikit-learn.org/stable/modules/linear_model.html) — المرجع الرسمي لنماذج `Ridge` و`Lasso` و`ElasticNet` و`LogisticRegression` متعدد الفئات.
- [scikit-learn — Lasso Path Visualization Example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_lasso_lars.html) — مثال رسمي لمسار تناثر معاملات `Lasso` مع تغيّر قوة التنظيم.
- [Google ML Crash Course — Linear & Logistic Regression](https://developers.google.com/machine-learning/crash-course/linear-regression) — شرح تفاعلي لدوال الخسارة والنزول التدريجي والانتظام.
- [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) — الأساس الإحصائي والهندسي للانحدار والتنظيم وتشخيص البواقي.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Linear Regression, Clearly Explained](https://www.youtube.com/watch?v=7ArmBVF2dCs) *(EN — شرح بصري دقيق للانحدار الخطي والمربعات الصغرى)*.
- [StatQuest — Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) *(EN — فهم الانحدار اللوجستي والاحتمالات ودالة الخسارة)*.
- [StatQuest — Regularization Part 2: Lasso (L1) Regression](https://www.youtube.com/watch?v=NGf0voTMlcs) *(EN — شرح بصري لكيفية تصفير `Lasso` لمعاملات الميزات غير المفيدة)*.
- [freeCodeCamp.org — Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg) *(EN — تطبيق عملي شامل لنماذج التصنيف والانحدار بلغة `Python`)*.

---

[المحطة السابقة: المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مقاييس التقييم وخطوط الأساس](../05-metrics-and-baselines/README.md)
