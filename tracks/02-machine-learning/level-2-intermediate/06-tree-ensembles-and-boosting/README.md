[المحطة السابقة: مقاييس التقييم وخطوط الأساس](../../level-1-beginner/05-metrics-and-baselines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تعلم الآلة الجدولي الحديث](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md)

---

# المحطة 06 — `Tree ensembles and boosting` | نماذج الأشجار والتعزيز (`Boosting`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/06-tree-ensembles-and-boosting/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` اشتقاق تايلور من الدرجة الثانية ووزن الورقة $w_j^*$ ومكسب الانقسام $\mathcal{G}_{\text{split}}$ + `45 د` بناء `ExactNewtonGBDT` بمتجهات `NumPy` ومقارنة `Bagging` ضد `Boosting` مع `early_stopping` + `40 د` تحدي المتعلّم `# TODO` لحساب خطوة نيوتن ومكسب الانقسام + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المبتدئ — نموذج تنبؤي بتقسيم آمن من التسرب](../../level-1-beginner/project-predictive-model-leakage-safe-split/README.md) · [المحطة 05 — مقاييس التقييم وخطوط الأساس](../../level-1-beginner/05-metrics-and-baselines/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tree_ensembles_boosting.py`](examples/tree_ensembles_boosting.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_tree_ensembles_checkpoint.py`](tests/test_tree_ensembles_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تفشل النماذج الخطية البسيطة والشجرة المفردة العميقة معاً في البيانات الجدولية الواقعية لسببين متعاكسين تماماً: النماذج الخطية تعاني من **التحيز المرتفع (`High Bias`)** لأنها لا تلتقط التفاعلات غير الخطية والعتبات الحادة دون هندسة يدوية مرهقة، بينما تعاني شجرة القرار المفردة غير المقيدة من **التباين المرتفع (`High Variance`)** إذ تحفظ ضوضاء التدريب (`LogLoss > 5.0` على بيانات الاختبار رغم دقة شبه مثالية على التدريب).

تعالج مجمّعات الأشجار هذين الفشلين بآليتين متكاملتين: يخفض **التجميع (`Bagging / Random Forest`)** التباين عبر متوسط مئات الأشجار المتوازية المستقلة، بينما يخفض **التعزيز التدرجي من الدرجة الثانية (`2nd-Order Newton-Raphson GBDT`)** التحيز ببناء أشجار ضحلة متتابعة تُحسّن دالة الخسارة باستخدام كلٍّ من التدرج الأول (`Gradient`) والانحناء الثاني (`Hessian`) وتنظيم $L_2$ ($\lambda$) وغرامة الأوراق ($\gamma$). لكن قوة التعزيز نفسها تجعله عرضةً لفرط التخصيص إذا تُرك يتوسع بلا **توقف مبكر (`early_stopping`)** يراقب خسارة التحقق.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- اشتقاق وتطبيق نواة تعزيز تدرجي دقيقة من الدرجة الثانية (`ExactNewtonGBDT`) بمتجهات `NumPy` لخسارة التصنيف الثنائي (`Binary Log-Loss`) مع وزن الورقة المثالي $w_j^*$ ومكسب الانقسام المنظّم $\mathcal{G}_{\text{split}}$ وإثبات التقارب الرتيب لخطوات نيوتن.
- تنفيذ مقارنة معيارية حتمية على بيانات جدولية غير خطية (`1,500` صف مقسّمة طبقياً `60% / 20% / 20%`) بين شجرة عميقة مفردة و`ExactNewtonGBDT` و`RandomForestClassifier` و`HistGradientBoostingClassifier` و`LGBMClassifier`.
- رصد **منحنيات التعلّم المرحلية (`Staged Learning Curves`)** لإثبات استقرار تباين `Random Forest` مقابل تدهور ذيل التعزيز دون إيقاف مبكر، وإثبات كيف يوقف `lightgbm.early_stopping` التدريب عند الجولة المثلى (`iter = 29 / 260`) مانعاً فرط التخصيص.
- معاينة الرسم التشخيصي المدمج (`image/png`) واجتياز [`tests/test_tree_ensembles_checkpoint.py`](tests/test_tree_ensembles_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **خط الأساس التجميعي الجدولي السريع** | **`HistGradientBoostingClassifier` أو `LGBMClassifier` مع `early_stopping`** | اختر `RandomForestClassifier` عندما تحتاج نموذجاً مقاوماً للضوضاء دون حساسية عالية لمعدل التعلّم أو في بيانات صغيرة عالية التباين | تدريب `LGBMClassifier` بمئات الأشجار دون مراقبة `eval_X/eval_y` و`early_stopping` |
| **التحكم في سعة الشجرة وفرط التخصيص** | **تقييد `num_leaves` (`15–31`) + `min_child_samples` + `reg_lambda` + `learning_rate` صغير (`0.03–0.08`)** | ارفع `max_depth` و`num_leaves` فقط مع عشرات الآلاف من الصفوف وتفاعلات عالية الرتبة | ترك `learning_rate >= 0.3` مع عدد جولات كبير أو إهمال غرامة `min_child_samples` |
| **التعامل مع بيانات عالية الضوضاء** | **تقليص `subsample` (`0.7–0.85`) و`colsample_bytree` (`0.7–0.85`) ورفع `reg_lambda`** | انتقل إلى `Random Forest` أو دمج (`Blending`) بين `Random Forest` و`LightGBM` لخفض التباين | الاعتماد على شجرة قرار واحدة عميقة كمرجع إنتاجي |
| **تنفيذ اختبارات سريعة ومستقرة في `CI`** | **تثبيت `n_jobs=1` و`verbose=-1` و`random_state` محدد** | فعّل تعدد الأنوية (`n_jobs=-1`) فقط في وظائف التدريب المنفصلة خارج الاختبارات المتوازية | تشغيل `LightGBM` أو `RandomForest` بجميع الأنوية داخل `pytest -n auto` مما يسبب تنافس الخيوط |

> **متى لا تستخدم نماذج الأشجار والتعزيز (`GBDT / Random Forest`)؟**
> لا تعتمد على الأشجار التجميعية وحدها في المسائل التي تتطلب **استقراءً خطياً خارج نطاق بيانات التدريب (`Extrapolation`)** مثل توقّع اتجاهات زمنية صاعدة باستمرار؛ لأن توقعات الأشجار ثابتة قطعياً (`Piecewise Constant`) ولا تتجاوز أبداً قيم الأوراق المرصودة في التدريب. كما لا تصلح الأشجار كبديل للنماذج العصبية على البيانات غير المهيكلة (الصور والصوت والنصوص الخام).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["بيانات جدولية غير خطية (1500 صف)"] --> BAG["Bagging: RandomForest (أشجار متوازية عميقة)"]
    BAG --> VAR["خفض التباين (Variance) دون تضخم الذيل"]
    DATA --> BOOST["2nd-Order GBDT: Gradient g_i + Hessian h_i"]
    BOOST --> GAIN["تعظيم مكسب الانقسام المنظم G_split"]
    GAIN --> LEAF["وزن الورقة المثالي w_j* = -G_j / (H_j + lambda)"]
    LEAF --> ES["مراقبة التحقق + early_stopping لمنع فرط التخصيص"]
```

### 1. تقريب تايلور من الدرجة الثانية (`2nd-Order Taylor Expansion`)

عند الجولة $t$ نُضيف شجرة جديدة $f_t(x)$ إلى التوقع التراكمي السابق $\hat{y}_i^{(t-1)}$ لتقليل دالة الهدف المنظّمة:

$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell\bigl(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\bigr) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

بتطبيق مفكوك تايلور من الدرجة الثانية حول $\hat{y}_i^{(t-1)}$ نحصل على التقريب التربيعي الدقيق:

$$\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[ \left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2}\left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T$$

وبالنسبة لخسارة التصنيف الثنائي (`Binary Log-Loss`) مع الاحتمال $p_i = \sigma(\hat{y}_i^{(t-1)})$ تكون المشتقتان الأولى والثانية:

$$g_i = \frac{\partial \ell}{\partial \hat{y}_i} = p_i - y_i, \qquad h_i = \frac{\partial^2 \ell}{\partial \hat{y}_i^2} = p_i(1 - p_i)$$

### 2. وزن الورقة المثالي بنقطة نيوتن (`Exact Newton Leaf Weight`)

بمساواة المشتقة بالنسبة لوزن الورقة $w_j$ بالصفر نحصل على الحل المغلق الفوري (مع $G_j = \sum_{i \in I_j} g_i$ و$H_j = \sum_{i \in I_j} h_i$):

$$w_j^* = -\frac{G_j}{H_j + \lambda}$$

### 3. مكسب الانقسام المنظّم (`Regularized Split Gain`)

بتعويض $w_j^*$ في $\tilde{\mathcal{L}}^{(t)}$ يتبين أن انقسام عقدة إلى فرع أيسر $(G_L, H_L)$ وفرع أيمن $(G_R, H_R)$ يُحسّن دالة الهدف بمقدار:

$$\mathcal{G}_{\text{split}} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

إذا كانت $\mathcal{G}_{\text{split}} \le 0$ ترفض الخوارزمية الانقسام تلقائياً؛ لأن الغرامة $\gamma$ تفوق التحسّن المتوقع في الخسارة.

---

## 3. أعطال التدريب الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تدهور `LogLoss` بعد عشرات الجولات في `GBDT`** | ارتفاع الثقة الخاطئة وتدهور معايرة الاحتمالات على الإنتاج | غياب `early_stopping` واستمرار الأشجار في ملاحقة الضوضاء | تفعيل `lgb.early_stopping(stopping_rounds=20)` على شريحة تحقق معزولة |
| **2. تباين مفرط للشجرة المفردة (`LogLoss > 5.0`)** | تقلّب حاد في القرارات عند تغيير طفيف في بيانات التدريب | نمو شجرة واحدة عميقة دون تجميع أو تقليم | الاستعاضة عنها بنموذج `RandomForest` أو `LightGBM` مضبوط الأوراق |
| **3. انقسامات ضعيفة على عينات ضئيلة** | إنشاء أوراق تحفظ قيماً شاذة فردية | إهمال `min_child_hessian` و`min_child_samples` و`reg_lambda` | فرض حد أدنى لمجموع الهيسيان وعدد العينات وتنظيم $L_2$ موجب |
| **4. استقراء مسطح خارج مدى التدريب** | فشل توقعات المبيعات والأسعار في فترات النمو غير المسبوق | طبيعة الأشجار القطعية الثابتة عند الأطراف | فصل الاتجاه الخطي (`Detrending`) أو استخدام نموذج هجين قبل الأشجار |
| **5. اختناق خيوط `OpenMP` أثناء التشغيل المتوازي** | بطء شديد أو تجمّد اختبارات `pytest -n auto` | تداخل خيوط `LightGBM` و`RandomForest` مع عمليات الاختبار المتوازية | ضبط `n_jobs=1` و`OMP_NUM_THREADS=1` و`verbose=-1` داخل الاختبارات |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يعرض تقارب `ExactNewtonGBDT` ومنحنيات التعلّم المرحلية لكلٍّ من `Bagging` مقابل `Boosting` مع علامة `early_stopping`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/tree_ensembles_boosting.py --out /tmp/sdc_t02_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_tree_ensembles_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [XGBoost Documentation — Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) — الاشتقاق الرياضي المرجعي لتقريب تايلور من الدرجة الثانية ووزن الورقة $w_j^*$ ومكسب الانقسام $\mathcal{G}_{\text{split}}$.
- [LightGBM Documentation — Features & Leaf-wise Architecture](https://lightgbm.readthedocs.io/en/stable/Features.html) — شرح بناء الأشجار بالهستوغرام والنمو حسب الورقة (`Leaf-wise`) وإيقاف التدريب المبكر.
- [scikit-learn — Ensemble Methods User Guide](https://scikit-learn.org/stable/modules/ensemble.html) — المرجع الرسمي لخوارزميات `RandomForestClassifier` و`HistGradientBoostingClassifier`.
- [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) — الفصل المرجعي حول أشجار القرار والتجميع والتعزيز التدرجي.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Decision and Classification Trees](https://www.youtube.com/watch?v=_L39rN6gz7Y) *(EN — بناء أشجار القرار ومعايير اختيار نقاط الانقسام)*.
- [StatQuest — Random Forests Part 1](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) *(EN — كيف يخفض التجميع العشوائي التباين دون رفع التحيز)*.
- [StatQuest — Gradient Boost Part 1](https://www.youtube.com/watch?v=3CC4N4z3GJc) *(EN — الفكرة الأساسية للتعزيز التدرجي المتتابع ومعدل التعلّم)*.

---

[المحطة السابقة: مقاييس التقييم وخطوط الأساس](../../level-1-beginner/05-metrics-and-baselines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تعلم الآلة الجدولي الحديث](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md)
