[المحطة السابقة: البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-benchmark-3-models-tuning/README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

---

# المحطة 10 — `Explainability and error analysis` | قابلية التفسير وتحليل الأخطاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/10-explainability-and-error-analysis/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` نظرية قيم شابلي `TreeSHAP` وفخ تخفيف الارتباط الخطي وتكاملات `PDP/ICE` + `45 د` تدريب `LightGBM` حقيقي وفحص `TreeExplainer` و`permutation_importance` الجماعية وتحليل شرائح الخطأ + `35 د` تحدي المتعلّم `# TODO` لبناء مدقّق شرائح الخطأ المهيكل + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 09 — البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/explainability_error_analysis.py`](examples/explainability_error_analysis.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_explainability_checkpoint.py`](tests/test_explainability_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تحقيق `ROC-AUC > 0.88` على مستوى المجموعة الكلية لا يمنع النموذج من الفشل بصمت على شريحة حرجة من العملاء (مثل الحسابات الناشئة ذات الملف الائتماني الرقيق `new_thin_file`)، كما أن استدعاء `feature_importances_` المدمج في الأشجار أو التبديل الفردي دون حذر ينتج تفسيرات مضلّلة! فعند وجود ميزتين مترابطتين بقوة ($r > 0.92$) مثل `credit_utilization_ratio` و`revolving_balance_ratio`، يسقط **فخ تخفيف أهمية التبديل (`Collinear Importance Dilution`)**: تبديل إحدى الميزتين منفردةً لا يُسقط الأداء كثيراً لأن الميزة التوأم تعوّضها! كما أن منحنى الاعتماد الجزئي المتوسط (`PDP`) قد يبدو مسطحاً بينما تخفي تحته منحنيات **`ICE`** ميولاً متعاكسة تماماً بين فئتين من العملاء.

تقدّم هذه المحطة منظومة تفسير وتشخيص أخطاء حقيقية فوق **`LGBMClassifier`** مُدرَّب على بيانات ائتمان جدولية (`1,800` صف): استخراج قيم **`TreeSHAP`** الدقيقة عبر `shap.TreeExplainer` والتحقق من **خاصية الجمعية الصارمة (`Additivity / Efficiency Axiom`)** $\phi_0 + \sum_{i=1}^d \phi_i(x) = f(x)$ بدقة أقل من `1e-5` مع مطابقتها أمام `pred_contrib=True` في `LightGBM`، وكشف **فخ التخفيف بالارتباط** عبر مقارنة `permutation_importance` الفردية ضد التبديل الجماعي (`Grouped Permutation`)، وحساب **`partial_dependence` (`PDP + ICE`)** لفضح التأثيرات غير المتجانسة، وأخيراً تشغيل **محلل شرائح الخطأ الآلي (`Subgroup Error Slicing`)** عبر `Pydantic v2` لالتقاط الشريحة الأضعف (`new_thin_file`) كمياً.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- تدريب **`LGBMClassifier(n_jobs=1, verbose=-1)`** حقيقي على بيانات جدولية (`1,800` صف) تضم زوجاً مترابطاً بقوة ($r > 0.92$) وشريحة ضعيفة الأداء (`new_thin_file`).
- استخراج التفسيرات المحلية والشمولية الدقيقة عبر **`shap.TreeExplainer`** وإثبات تحقق الجمعية $\phi_0 + \sum \phi_i(x) = f(x)$ بدقة `< 1e-5` وتطابقها مع `pred_contrib=True`.
- تنفيذ **`sklearn.inspection.permutation_importance`** على الاختبار المحجوز ومقارنتها بالتبديل الجماعي لفضح **تخفيف الأهمية عند الارتباط الخطي** (`Grouped Drop > 1.3x Single Sum`).
- حساب **`sklearn.inspection.partial_dependence`** (`kind="both"`) ومقارنة متوسط `PDP` أمام منحنيات **`ICE`** الفردية التي تكشف الميول المتعاكسة.
- بناء محلل **شرائح الأخطاء (`Subgroup Error Slicing`)** عبر الفئات والربيعات لاكتشاف ارتفاع `FN Rate` في شريحة `new_thin_file` واجتياز [`tests/test_explainability_checkpoint.py`](tests/test_explainability_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تفسير نماذج `GBDT` محلياً وشمولياً** | **Exact `shap.TreeExplainer` (أو `pred_contrib=True` السريع في `LightGBM`)** | استخدم `KernelExplainer` أو `PermutationExplainer` فقط للنماذج غير الشجرية مثل الشبكات العصبية | الاعتماد على `split_count` الافتراضي في الأشجار (يتحيز للميزات المتصلة وعالية التعددية) |
| **قياس الأهمية التنبؤية على الاختبار المحجوز** | **`permutation_importance` على الاختبار + التبديل الجماعي للميزات المترابطة ($r > 0.8$)** | عند توفر عدد كبير من الميزات المترابطة ادمج تجميع الارتباط (`Hierarchical Clustering`) قبل التبديل | تشغيل `permutation_importance` على بيانات التدريب أو تفسير انخفاض ميزة مرتبطة كغياب أثر |
| **فحص اتجاه وتفاعل ميزة معينة** | **`partial_dependence(..., kind="both")` لعرض `PDP` فوق منحنيات `ICE`** | استخدم `SHAP Dependence Plot` عندما تريد تلوين التفاعل تلقائياً بأقوى ميزة متفاعلة | قراءة منحنى `PDP` المتوسط وحده دون فحص تشتت منحنيات `ICE` |
| **توجيه تحسين النموذج قبل الإطلاق** | **تحليل شرائح الخطأ (`Subgroup Error Slicing`: `FNR` و`Brier` و`Precision/Recall`)** | أضف اختبار عدم التفاوت (`Fairness / Disparity Audit`) للسمات الحساسة والمنظمة قانونياً | الاكتفاء بالمقياس الإجمالي العام دون تفكيك الأخطاء عبر الشرائح الصغيرة والحرجة |

> **متى لا تثق بقيم `SHAP` كسبب حقيقي (`Causality vs. Attribution`)؟**
> تقيس قيم `SHAP` كيف **ينسب النموذج توقعه** إلى المدخلات المتاحة (`Predictive Attribution`) ولا تثبت أبداً **علاقة سببية في الواقع (`Causal Effect`)**! فإذا كان النموذج يعتمد على ميزة بديلة (`Proxy`) مرتبطة بالخطر مثل «عدد الاستعلامات الائتمانية»، فإن إظهار قيمة `SHAP` موجبة عالية لا يعني أن منع الاستعلام سيخفض تعثر العميل فعلياً؛ بل يعني فقط أن النموذج استغل هذا الارتباط للتنبؤ. عند اتخاذ قرارات تدخّل حقيقية (تعديل تسعير أو سياسة علاجية)، انتقل إلى أدوات **الاستدلال السببي (`Causal Inference`)** في المستوى المتقدم.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    MOD["LGBMClassifier مُدرَّب"] --> SHAP["Exact TreeSHAP (محلي + شمولي + تحقق الجمعية)"]
    MOD --> PERM["Permutation Importance (فردي مقابل جماعي للارتباط)"]
    MOD --> PDP["PDP + ICE (كشف التأثيرات غير المتجانسة)"]
    MOD --> SLICE["Subgroup Error Slicing (كشف فجوة FNR في new_thin_file)"]
    SLICE --> ACT["توجيه جمع البيانات وهندسة الميزات للشريحة الضعيفة"]
```

### 1. صيغة قيم شابلي وخاصية الجمعية (`Shapley Value & Efficiency Axiom`)

في نظرية الألعاب التعاونية، تُعرّف مساهمة الميزة $i$ في التوقع $f(x)$ كمتوسط مساهمتها الهامشية عبر جميع المجموعات الجزئية $S \subseteq \mathcal{F} \setminus \{i\}$ من بقية الميزات ($d = |\mathcal{F}|$):

$$\phi_i(x) = \sum_{S \subseteq \mathcal{F} \setminus \{i\}} \frac{|S|!\,(d - |S| - 1)!}{d!} \Bigl[ f_{S \cup \{i\}}(x_{S \cup \{i\}}) - f_S(x_S) \Bigr]$$

وتضمن **مسلّمة الجمعية (`Additivity / Efficiency`)** أن مجموع القيمة الأساسية $\phi_0 = \mathbb{E}[f(X)]$ وكل مساهمات الميزات يساوي مخرج النموذج الخام تماماً لكل عينة:

$$\phi_0 + \sum_{i=1}^{d} \phi_i(x) = f(x)$$

وفي نماذج الأشجار يحسب **`TreeSHAP`** هذه القيمة بدقة تامة وبزمن حدودي $O(T L D^2)$ بدلاً من $O(2^d)$.

### 2. تكامل الاعتماد الجزئي (`Partial Dependence — PDP`) مقابل `ICE`

لتقييم أثر مجموعة فرعية من الميزات $S$ مع تهميش بقية الميزات $C = \mathcal{F} \setminus S$، يُعرّف الاعتماد الجزئي بالتكامل (ويُقدّر تجريبياً بمتوسط `ICE` عبر $n$ عينة اختبار):

$$\hat{f}_S(x_S) = \mathbb{E}_{X_C}\bigl[ f(x_S, X_C) \bigr] \approx \frac{1}{n}\sum_{j=1}^{n} f\bigl(x_S, x_C^{(j)}\bigr)$$

بينما تعرض منحنيات **`ICE`** كل دالة فردية $f(x_S, x_C^{(j)})$ على حدة؛ فإذا تساوت ميول موجبة وسالبة بين مجموعتين، يلغيها المتوسط في $\hat{f}_S(x_S)$ وتبقى واضحة تماماً في `ICE`.

---

## 3. أعطال التفسير وتحليل الأخطاء الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تجاهل تخفيف الارتباط الخطي في التبديل** | حذف ميزتين أساسيتين بالخطأ بدعوى انخفاض أهميتهما الفردية | تعويض الميزة التوأم ($r > 0.92$) أثناء تبديل زميلتها منفردة | تشغيل **التبديل الجماعي (`Grouped Permutation`)** ومقارنته مع `TreeSHAP` |
| **2. الخلط بين `SHAP` والسببية (`Causality`)** | تصميم سياسات تدخل أعمال غير فعالة أو ضارة | اعتبار المساهمة التنبؤية أثراً سببياً مباشراً | توثيق أن `SHAP` يفسر *النموذج* لا *العالم*، والاعتماد على تجارب `A/B` أو الاستدلال السببي للتدخل |
| **3. الاعتماد على `PDP` المتوسط فقط** | إخفاء سلوك خطير متضاد بين شرائح العملاء | إلغاء الميول الموجبة والسالبة عند أخذ المتوسط | رسم منحنيات **`ICE`** مع `PDP` (`kind="both"`) وفحص تشتت الميول |
| **4. إهمال تحليل الأخطاء حسب الشرائح (`Slicing`)** | فشل صامت وعالٍ في `FN Rate` على الحسابات الناشئة (`new_thin_file`) | هيمنة الشرائح الكبيرة على المتوسط العام للأداء | فرض تقرير `Subgroup Error Slicing` إلزامياً قبل كل إطلاق وإغلاق الفجوة ببيانات/ميزات موجهة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تعرض مقارنة `TreeSHAP` أمام تخفيف التبديل، ومخطط المساهمة المحلية، ومنحنيات `PDP + ICE` ذات الميول المتعاكسة، وتقرير شرائح الخطأ (`new_thin_file`)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/explainability_error_analysis.py --out /tmp/sdc_t02_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_explainability_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [SHAP Official Documentation — Introduction to Shapley Values](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html) — المدخل الرسمي لتفسير النماذج بقيم شابلي والفرق بين الارتباط والسببية.
- [SHAP Official Reference — TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) — توثيق خوارزمية `TreeSHAP` الدقيقة لنماذج الأشجار و`LightGBM`.
- [scikit-learn — Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) — التوثيق الرسمي لأهمية التبديل وتحذيرات الميزات المترابطة.
- [scikit-learn — Partial Dependence & ICE Plots](https://scikit-learn.org/stable/modules/partial_dependence.html) — شرح `PDP` ومنحنيات `ICE` لاكتشاف التأثيرات غير المتجانسة.
- [Christoph Molnar — Interpretable Machine Learning (SHAP Chapter)](https://christophm.github.io/interpretable-ml-book/shap.html) — المرجع المفتوح الأوسع لتفسير نماذج تعلّم الآلة وتحذيراته العملية.

### شروحات فيديو مختارة (YouTube)
- [IBM Technology — What is Explainable AI?](https://www.youtube.com/watch?v=jFHPEQi55Ko) *(EN — مدخل واضح لمفهوم قابلية التفسير والشفافية في نماذج الذكاء الاصطناعي)*.
- [A Data Odyssey — SHAP values for beginners | What they mean and their applications](https://www.youtube.com/watch?v=MQ6fFDwjuco) *(EN — شرح عملي لقيم SHAP وتفسيرها المحلي والشمولي وتطبيقاتها في تشخيص النماذج)*.
- [StatQuest — Bias and Variance Tradeoff](https://www.youtube.com/watch?v=EuBBz3bI-aA) *(EN — تشخيص مصادر خطأ النموذج قبل توجيه تحسينات البيانات والميزات)*.

---

[المحطة السابقة: البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-benchmark-3-models-tuning/README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
