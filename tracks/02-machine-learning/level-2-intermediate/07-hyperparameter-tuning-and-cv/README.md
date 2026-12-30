[المحطة السابقة: تعلّم الآلة الجدولي الحديث](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md)

---

# المحطة 07 — `Hyperparameter tuning and CV` | ضبط المعاملات الفائقة والتحقق المتقاطع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/07-hyperparameter-tuning-and-cv/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` التحقق المتداخل ولعنة الفائز وتحسين `TPE` وتفوّق باريتو + `45 د` مقارنة `Grid` و`Random` و`Halving` و`Optuna TPE+MedianPruner` مع `Nested CV` وجبهة باريتو + `35 د` تحدي المتعلّم `# TODO` لاستخراج جبهة باريتو غير المسوّدة + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 06b — تعلّم الآلة الجدولي الحديث](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cv_and_tuning.py`](examples/cv_and_tuning.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_hpo_nested_cv_checkpoint.py`](tests/test_hpo_nested_cv_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تقسيم البيانات إلى `Train/Test` مرة واحدة فقط يجعل التقييم رهينةً لحظِّ تلك العينة، بينما استخدام نفس طيّات التحقق لعشرات المحاولات في ضبط المعاملات (`Hyperparameter Optimization`) يسرّب قرارات الاختيار إلى التقييم ويُنتج ما يُعرف بظاهرة **لعنة الفائز (`Winner's Curse / Selection Optimism`)**؛ إذ تختار الخوارزمية التركيبة التي صادفت أعلى ضوضاء موجبة على طيّات التحقق، فتُظهر نتيجةً وردية متفائلة تنهار فور النشر! كما أن التركيز على دقة التنبؤ وحدها دون قياس كلفة الاستدلال يُنتج نماذج ضخمة تفشل في اتفاقيات زمن الاستجابة (`Latency SLA`).

تقدّم هذه المحطة منظومة الضبط الإنتاجي الصادق فوق خط أنابيب خالٍ من التسرب (`Pipeline(SimpleImputer + LGBMClassifier)`): مقارنة منهجية بين أربع إستراتيجيات بحث (`GridSearchCV` و`RandomizedSearchCV` و`HalvingRandomSearchCV` و`Optuna TPESampler + MedianPruner`)، ثم تطبيق **التحقق المتداخل (`Nested Cross-Validation`)** لقياس فجوة التفاؤل $\Delta_{\text{optimism}} = \bar{S}_{\text{inner}} - \bar{S}_{\text{outer}}$ كمياً، وأخيراً **التحسين متعدد الأهداف (`Multi-Objective Pareto HPO`)** لموازنة `PR-AUC` أمام تعقيد الأوراق وزمن استدلال `p95`.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- مقارنة أربع إستراتيجيات بحث (`Grid` و`Random` و`HalvingRandom` و`Optuna TPE + MedianPruner`) على خط أنابيب آمن من التسرب (`Pipeline + LGBMClassifier`) مع التقليم المبكر للتجارب الضعيفة عبر طيّات التحقق.
- تنفيذ **التحقق المتداخل الحقيقي (`Nested CV`)** وفصل حلقة الضبط الداخلية عن التقييم الخارجي النزيه، مع قياس **تفاؤل لعنة الفائز** $\Delta_{\text{optimism}} = \bar{S}_{\text{inner}} - \bar{S}_{\text{outer}}$ رقمياً.
- تنفيذ **تحسين باريتو متعدد الأهداف في `Optuna`** (`directions=["maximize", "minimize"]`) لتعظيم `PR-AUC` وتقليل تعقيد الأوراق وزمن استدلال `p95`، واستخراج الجبهة المثلى غير المسوّدة (`Pareto Front`) وإثبات عدم سيادة أي تجربة عليها.
- معاينة الرسوم التشخيصية المدمجة (`image/png`: تاريخ تجارب `Optuna` وفجوة `Nested CV` وجبهة باريتو) واجتياز [`tests/test_hpo_nested_cv_checkpoint.py`](tests/test_hpo_nested_cv_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **ضبط نماذج `GBDT` (`4–10` معاملات)** | **`Optuna` مع `TPESampler` + `MedianPruner` (أو `HyperbandPruner`)** | اختر `RandomizedSearchCV` أو `HalvingRandomSearchCV` إذا أردت حزمة `scikit-learn` فقط دون `Optuna` | استخدام `GridSearchCV` الشامل على أكثر من `3` معاملات متصلة أو لوغاريتمية |
| **تقدير التعميم الصادق عند صغر البيانات أو مقارنة عائلات نماذج** | **التحقق المتداخل (`Nested CV`)** | في البيانات الضخمة (`> 100K` صف) يكفي تقسيم ثلاثي (`Train / Val / Locked Test`) أو `Nested CV` من `3` طيّات | الإبلاغ عن أفضل نتيجة في الحلقة الداخلية كأداء متوقع في الإنتاج |
| **توازن الدقة وزمن الاستدلال الإنتاجي** | **تحسين باريتو متعدد الأهداف (`NSGAIISampler`) مع قيد `p95 Latency`** | استخدم دالة هدف واحدة مقيدة فقط إذا كانت الميزانية محدودة جداً (`< 15` تجربة) | اختيار النموذج الأعلى بمقدار `+0.002` في `PR-AUC` مقابل تضاعف زمن الاستجابة `5x` |
| **عزل المعالجة المسبقة أثناء الضبط** | **تغليف كل التحويلات داخل `sklearn.pipeline.Pipeline` قبل تمريرها للبحث** | لا بديل مقبول أبداً عند وجود تعويض أو تقييس أو ترميز متعلّم من البيانات | استدعاء `SimpleImputer.fit_transform` أو `StandardScaler` على كامل البيانات قبل `CV` |

> **متى لا تستخدم `GridSearchCV` أو التحسين البايزي المعقد؟**
> لا تستخدم `GridSearchCV` عندما يتجاوز عدد المعاملات ثلاثة؛ لأن عدد التجارب ينفجر أسياً ويُهدر معظم الميزانية على أبعاد غير مؤثرة. ولا تُفرط في تشغيل مئات تجارب `Optuna` على مجموعة بيانات صغيرة (`< 500` صف)؛ لأن الإفراط في الضبط يعظّم **لعنة الفائز (`Overfitting to Validation`)** بدلاً من تحسين التعميم الحقيقي — في هذه الحالة استثمر الجهد أولاً في جودة البيانات وهندسة الخصائص وقوة خط الأساس.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart TD
    DATA["البيانات الكاملة"] --> OUTER["Outer Stratified K-Fold (اختبار خارجي نزيه)"]
    OUTER --> DEV["Outer Dev Split"]
    OUTER --> TE["Outer Locked Fold"]
    DEV --> INNER["Inner CV + Optuna TPE / MedianPruner"]
    INNER --> BEST["أفضل معاملات داخلية + S_inner"]
    BEST --> REFIT["إعادة تدريب Pipeline على DEV وتقييم واحد على TE -> S_outer"]
    REFIT --> GAP["قياس التفاؤل: Delta_optimism = S_inner - S_outer"]
```

### 1. مقدّر بارزن الشجري (`Tree-structured Parzen Estimator — TPE`)

بدلاً من نمذجة $p(y \mid x)$ مباشرةً كالعمليات الغاوسية، تقسّم خوارزمية `TPE` في `Optuna` التجارب السابقة حول عتبة جودة $y^*$ إلى كثافة التجارب الجيدة $\ell(x) = p(x \mid y \ge y^*)$ وكثافة بقية التجارب $g(x) = p(x \mid y < y^*)$، وتثبت أن تعظيم **التحسّن المتوقع (`Expected Improvement`)** يكافئ تعظيم النسبة:

$$x_{\text{next}} = \arg\max_{x} \frac{\ell(x)}{g(x)}$$

### 2. فجوة تفاؤل التحقق المتداخل (`Nested CV Winner's Curse Bias`)

لأن اختيار الحد الأقصى عبر $M$ تجربة يلتقط التباين العشوائي الموجب داخل طيّات التحقق (`Selection Bias`)، نُعرّف فجوة التفاؤل الكمية عبر الطيّات الخارجية $K_{\text{out}}$ كما يلي:

$$\Delta_{\text{optimism}} = \bar{S}_{\text{inner}} - \bar{S}_{\text{outer}} = \frac{1}{K_{\text{out}}}\sum_{k=1}^{K_{\text{out}}} \left(\max_{\theta \in \Theta} \hat{S}_{\text{inner}}^{(k)}(\theta) - S_{\text{outer}}^{(k)}(\hat{\theta}_k^*)\right)$$

كلما صغر حجم البيانات أو اتسع فضاء البحث $\Theta$ زادت $\Delta_{\text{optimism}}$، مما يجعل `Nested CV` ضرورةً لاختيار النموذج الصادق.

### 3. السيادة في جبهة باريتو (`Pareto Dominance`)

عند تعظيم الجودة $f_1(\theta) = \text{PR-AUC}$ وتقليل الكلفة $f_2(\theta) = \text{Latency/Complexity}$، نقول إن الإعداد $\theta_a$ **يسود (`Dominates`)** الإعداد $\theta_b$ (ونكتب $\theta_a \succ \theta_b$) إذا وفقط إذا تحقق:

$$f_1(\theta_a) \ge f_1(\theta_b) \quad \land \quad f_2(\theta_a) \le f_2(\theta_b) \quad \land \quad \bigl(f_1(\theta_a) > f_1(\theta_b) \ \lor\ f_2(\theta_a) < f_2(\theta_b)\bigr)$$

وتتشكّل **جبهة باريتو (`Pareto Front`)** من كل الإعدادات التي لا يسودها أي إعداد آخر في الدراسة.

---

## 3. أعطال ضبط المعاملات الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. الإبلاغ عن أفضل نتيجة ضبط داخلي كأداء إنتاجي** | هبوط مفاجئ في المقاييس بعد الإطلاق الفعلي | الوقوع في فخ **لعنة الفائز** وتجاهل تحيز الاختيار | تطبيق `Nested CV` والإبلاغ عن المتوسط والانحراف المعياري الخارجيين (`mean ± std`) |
| **2. تسرّب المعالجة المسبقة عبر طيّات `CV`** | تضخم مصطنع لنتائج الضبط وفشل على البيانات الجديدة | تنفيذ `SimpleImputer` أو `StandardScaler` قبل تقسيم الطيّات | وضع جميع المحولات داخل `sklearn.pipeline.Pipeline` قبل تمريرها إلى `CV` أو `Optuna` |
| **3. إهدار الميزانية على بحث شبكي متعدد الأبعاد** | ساعات من الحوسبة دون تغطية النطاقات اللوغاريتمية لمعدل التعلّم | أخذ عينات خطية ثابتة وتكرار قيم المعاملات غير الحساسة | استبداله بمحرك `Optuna TPESampler` (مع `log=True`) و`MedianPruner` أو `HalvingRandomSearchCV` |
| **4. اختيار نموذج بطيء مقابل مكسب دقة هامشي** | انتهاك مهلة `p95 Latency` في واجهة الخدمة الإنتاجية | التحسين أحادي الهدف دون إدراج تعقيد الأوراق أو الكمون | اعتماد تحسين باريتو متعدد الأهداف واختيار نقطة التشغيل ضمن ميزانية الكمون |
| **5. ضجيج سجلات `Optuna` وتنافس خيوط `CI`** | تضخم المخرجات وبطء شديد في الاختبارات المتوازية | ترك مستوى سجلات `Optuna` عند `INFO` وتشغيل `n_jobs=-1` | ضبط `optuna.logging.set_verbosity(WARNING)` و`n_jobs=1` و`verbose=-1` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تعرض تاريخ تجارب `Optuna TPE + MedianPruner` ومقارنة `Nested CV` (الداخلي المتفائل ضد الخارجي النزيه) وجبهة باريتو متعددة الأهداف، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/cv_and_tuning.py --out /tmp/sdc_t02_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_hpo_nested_cv_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Tuning the Hyper-parameters of an Estimator](https://scikit-learn.org/stable/modules/grid_search.html) — الدليل الرسمي لأدوات `GridSearchCV` و`RandomizedSearchCV` و`HalvingRandomSearchCV`.
- [scikit-learn — Nested versus Non-Nested Cross-Validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) — الإثبات الرسمي لفرق التفاؤل بين التحقق غير المتداخل والمتداخل.
- [Optuna Official Tutorial — Efficient Optimization Algorithms (TPE & Pruning)](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html) — المرجع الرسمي لخوارزمية `TPESampler` وإستراتيجيات التقليم مثل `MedianPruner`.
- [Optuna Official Recipe — Multi-Objective Optimization (Pareto Front)](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html) — دليل التحسين متعدد الأهداف واستخراج جبهة باريتو غير المسوّدة.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Cross Validation Fundamentals](https://www.youtube.com/watch?v=fSytzGwwBVw) *(EN — أساسيات التحقق المتقاطع وعزل التقييم عن الضبط)*.
- [StatQuest — Bias and Variance Tradeoff](https://www.youtube.com/watch?v=EuBBz3bI-aA) *(EN — فهم توازن التحيز والتباين أثناء ضبط المعاملات الفائقة)*.
- [StatQuest — XGBoost in Python from Start to Finish](https://www.youtube.com/watch?v=GrJP9FLV3FE) *(EN — تطبيق عملي لضبط معاملات التعزيز التدرجي والتحقق المتقاطع)*.

---

[المحطة السابقة: تعلّم الآلة الجدولي الحديث](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md)
