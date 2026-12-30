[المحطة السابقة: الاستدلال السببي والتعلّم الآلي السببي](../14-causal-inference-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-forecasting-or-recommendation-benchmark/README.md)

---

# المحطة 15 — `Robustness and fairness` | المتانة والعدالة في النماذج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/15-robustness-and-fairness/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` اشتقاق `DPD` و`EOD` ومبرهنة الاستحالة لكلاينبرغ-شولديكوفا واختبارات إجهاد المتانة + `45 د` مختبر `Fairlearn` على تقسيم صارم `Train / Cal / Test` بعدد `3,000` صف عبر `LGBMClassifier` و`ThresholdOptimizer` واختبارات الضوضاء والانزياح والبيانات المفقودة + `30 د` تحدي المتعلّم `# TODO` لبناء تدقيق الشرائح وحساب `DPD` و`EOD` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 14 — الاستدلال السببي والتعلّم الآلي السببي](../14-causal-inference-overview/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/robustness_and_fairness.py`](examples/robustness_and_fairness.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_robustness_fairness_checkpoint.py`](tests/test_robustness_fairness_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

حذف العمود الحساس من مصفوفة التدريب (**العدالة عبر الجهل — `Fairness through Unawareness`**) لا يمنع التحيز الخوارزمي أبداً؛ لأن الخصائص البديلة (`Proxy Features`) كالحي أو نوع الجهاز تستعيد ارتباط السمة المحمية بصمت وتنتج فجوات كبيرة في معدلات القبول والالتقاط! والأسوأ أن معايرة عتبات العدالة على شريحة الاختبار نفسها تُنتج **تسرّباً معايرياً زائفاً** يخفي التكلفة الحقيقية للتخفيف، كما أن النماذج الهشّة قد تفشل فجأة تحت ضوضاء حسّية أو انزياح توزيعي أو قفزة في القيم المفقودة (`15%` – `30%`).

تستبدل هذه المحطة أي مُقيّمات ثابتة أو تسرّب داخل العينة بمختبر إنتاجي حقيقي عبر **`Fairlearn`** و**`LightGBM`** و**`scikit-learn`** على مجموعة أهلية ائتمانية متعددة المجموعات (`3,000` صف بمعدلات أساس غير متساوية `Group_A ~57%` مقابل `Group_B ~35%` وخصائص بديلة مرتبطة بالمجموعة)، مقسّمة بصرامة إلى **`train` (`1,500`) / `cal` (`750`) / `test` مقفلة (`750`)**:
- **تدقيق `Fairlearn` المفصّل (`MetricFrame`):** تدريب `LGBMClassifier(n_jobs=1, verbose=-1)` و`LogisticRegression` منظّم على `train` دون عمود المجموعة، ثم قياس التباين على `test` عبر `MetricFrame` و`demographic_parity_difference` (`DPD ~0.277`) و`equalized_odds_difference` (`EOD ~0.209`) لإثبات فشل نهج الإخفاء وحده.
- **الإثبات التجريبي لمبرهنة الاستحالة (`Kleinberg–Chouldechova Impossibility`):** إظهار أن فرض تساوي الاحتمالات (`Equalized Odds`) عند اختلاف معدلات الأساس بين المجموعات يخفض `EOD` بشدة (`0.209 -> 0.052`)، لكنه **يرفع فجوة الدقة الإيجابية / المعايرة الشرائحية (`PPV Gap`: `0.116 -> 0.158`)** — وهو قيد رياضي حتمي لا يمكن لأي خوارزمية كسره في آنٍ واحد!
- **تخفيف ما بعد التدريب دون تسرّب (`Fairlearn ThresholdOptimizer`):** ملاءمة `ThresholdOptimizer(constraints="equalized_odds", prefit=True)` **حصراً على شريحة `cal`** ثم تقييم خفض الفجوة (`-75%` في `EOD`) مقابل أثر الدقة (`76.0% -> 74.8%`) **حصراً على شريحة `test` المقفلة**.
- **حزمة إجهاد المتانة (`Robustness Stress Suite`):** مقارنة تدهور `LGBMClassifier` مقابل `LogisticRegression` تحت ضوضاء غاوسية متدرّجة (`0.0 -> 0.50` من الانحراف المعياري ومعدل انقلاب القرار `Flip Rate`)، وانزياح المتغيرات (`Covariate Shift`)، وقفزات البيانات المفقودة (`15%` و`30% NaN`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تدقيق العدالة الأولي** | **`fairlearn.metrics.MetricFrame` على شريحة `test` مقفلة (`TPR` و`FPR` و`Selection Rate` و`PPV`)** | أضف تقاطع الشرائح (`Intersectional Slices`) عند وجود أكثر من سمة محمية | الاعتماد على الدقة الكلية وحدها أو إخفاء العمود الحساس دون قياس الفجوات |
| **اختيار معيار العدالة** | **`Equalized Odds` أو `Equal Opportunity` في الائتمان والتوظيف والصحة** | اختر `Demographic Parity` فقط عند وجود سياسة قانونية تفرض تساوي نسب القبول المطلقة | محاولة إرضاء المعايرة الشرائحية و`Equalized Odds` معاً عند اختلاف معدلات الأساس |
| **تخفيف التحيز اللاحق (`Post-Processing`)** | **`ThresholdOptimizer` مدرّب حصراً على شريحة `cal` مستقلة عن `train` و`test`** | انتقل إلى `ExponentiatedGradient` (`In-Processing`) أو إصلاح البيانات عند منع استخدام السمة الحساسة وقت الاستدلال | ضبط عتبات الشرائح على بيانات الاختبار أو على بيانات التدريب نفسها |
| **اختبار المتانة قبل الإطلاق** | **بوابة إجهاد ثلاثية: ضوضاء غاوسية (`Flip Rate`) + انزياح توزيعي + فقدان بيانات (`15%/30%`)** | أضف اختبارات خصومية مخصصة (`Adversarial Slices`) للنماذج غير الجدولية أو الحرجة أمنياً | إطلاق نموذج عالي `PR-AUC` على بيانات نظيفة دون قياس هشاشته تحت الفقدان أو الانزياح |

> **متى لا يكفي تعديل العتبات اللاحق (`Post-Processing`)؟**
> يفيد **`ThresholdOptimizer`** فقط عندما يكون التحيز ناتجاً عن فرق عتبة قرار فوق درجات احتمالية جيدة الترتيب لكل مجموعة، كما أنه يتطلب توفر السمة الحساسة لحظة التنبؤ (أو تمريرها لآلية العتبة) ويستخدم عشوائية طفيفة قرب الحدود في بعض القيود. لذلك **لا يكفي تعديل العتبات اللاحق** عندما: (1) يحظر القانون أو السياسة استخدام السمة الحساسة وقت الاستدلال (عندها نلجأ إلى `In-Processing` مثل `ExponentiatedGradient` أو إزالة الخصائص البديلة غير المبرّرة)، أو (2) تكون **جودة التسميات التاريخية نفسها متحيزة (`Label Bias`)** أو مفقودة لشريحة أقلية (تعديل العتبة لا يصحّح تسمية خاطئة، بل يجب إصلاح جمع البيانات وتدقيق المصدر!)، أو (3) يفتقر النموذج أصلاً إلى قوة تمييز داخل شريحة الأقلية فتنتج الموازنة قرارات عشوائية تضرّ بجميع الأطراف.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["بيانات ائتمان متعددة المجموعات (3,000 صف + خصائص بديلة)"] --> SPLIT["تقسيم طبقي صارم (Train 1,500 / Cal 750 / Test 750)"]
    SPLIT --> MOD["تدريب LGBMClassifier و LogisticRegression على Train دون المجموعة"]
    MOD --> AUDIT["تدقيق Fairlearn MetricFrame (DPD · EOD · PPV) على Test"]
    MOD --> POST["ملاءمة ThresholdOptimizer(equalized_odds) على Cal فقط"]
    POST --> EVAL["تقييم الخفض ومقايضة الاستحالة على Test المقفلة"]
    MOD --> STRESS["إجهاد المتانة: ضوضاء غاوسية + انزياح + فقدان 15%/30%"]
```

### 1. مقاييس العدالة الخوارزمية (`DPD` و`EOD`)

بفرض وجود مجموعات محمية $g \in \mathcal{G}$ وتنبؤ ثنائي $\hat{Y} \in \{0, 1\}$، يعرّف **فرق التكافؤ الديموغرافي (`Demographic Parity Difference`)** و**فرق تساوي الاحتمالات (`Equalized Odds Difference`)** بالصيغتين:

$$\text{DPD} = \max_{g \in \mathcal{G}} \mathbb{P}(\hat{Y} = 1 \mid G = g) - \min_{g \in \mathcal{G}} \mathbb{P}(\hat{Y} = 1 \mid G = g)$$

$$\text{EOD} = \max\!\Bigl(\max_{g, g'} \left|\text{TPR}_g - \text{TPR}_{g'}\right|,\; \max_{g, g'} \left|\text{FPR}_g - \text{FPR}_{g'}\right|\Bigr)$$

### 2. متطابقة مبرهنة الاستحالة (`Kleinberg–Chouldechova Impossibility Trade-Off`)

يربط قانون بايز لكل مجموعة $g$ بين معدل الأساس $p_g = \mathbb{P}(Y = 1 \mid G = g)$ والدقة الإيجابية $\text{PPV}_g = \mathbb{P}(Y = 1 \mid \hat{Y} = 1, G = g)$ ومعدلي الخطأ $\text{TPR}_g$ و$\text{FPR}_g$ بالمتطابقة الجبرية الدقيقة:

$$\text{FPR}_g = \frac{p_g}{1 - p_g} \cdot \frac{1 - \text{PPV}_g}{\text{PPV}_g} \cdot \text{TPR}_g$$

تثبت هذه المعادلة مباشرةً أنه عندما **تختلف معدلات الأساس** ($p_A \ne p_B$) ولا يكون المصنّف مثالياً تماماً ($\text{FPR} > 0$)، **يستحيل رياضياً** تحقق تساوي الدقة الإيجابية والمعايرة ($\text{PPV}_A = \text{PPV}_B$) وتساوي الاحتمالات ($\text{TPR}_A = \text{TPR}_B$ و$\text{FPR}_A = \text{FPR}_B$) في الوقت نفسه؛ لذا يؤدي فرض `Equalized Odds` حتماً إلى انفتاح فجوة `PPV` بين المجموعتين!

### 3. معدل انقلاب القرار تحت الضوضاء (`Perturbation Flip Rate`)

لقياس استقرار الحدود الفاصلة عند إضافة اضطراب غاوسي $\epsilon \sim \mathcal{N}(0, \sigma^2 \Sigma_X)$ على شريحة الاختبار:

$$\text{FlipRate}(\sigma) = \frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} \mathbb{I}\!\left(\hat{y}(x_i + \epsilon_i) \ne \hat{y}(x_i)\right)$$

---

## 3. أعطال العدالة والمتانة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. العدالة عبر الجهل (`Unawareness`)** | فجوة `EOD > 0.20` رغم حذف عمود المجموعة الحساسة | تسرّب المجموعة عبر خصائص بديلة (`neighborhood_proxy` و`device_proxy`) | تدقيق `MetricFrame` صراحةً عبر المجموعات ومراجعة الخصائص البديلة |
| **2. تسرّب عتبات العدالة (`Threshold Leakage`)** | فجوة `EOD ~0.00` على التقارير وارتفاعها إلى `> 0.12` في الإنتاج | ملاءمة `ThresholdOptimizer` على بيانات الاختبار أو التدريب | عزل شريحة `cal` مخصصة لملاءمة `ThresholdOptimizer` وتقييمه على `test` مقفلة |
| **3. تجاهل مبرهنة الاستحالة (`Impossibility`)** | تعارض تقارير فريق المخاطر (المعايرة) مع فريق الامتثال (`EOD`) | السعي لتحقيق معايرة متطابقة و`Equalized Odds` تحت معدلات أساس مختلفة | توثيق المقايضة بالمتطابقة الجبرية واختيار أولوية معيار العدالة مع أصحاب المصلحة |
| **4. هشاشة الإنتاج تحت الفقدان والانزياح** | هبوط حاد في `PR-AUC` أو تضاعف فجوة العدالة عند تعطل مصدر بيانات | عدم اختبار النموذج أمام `15%–30%` فقدان أو انزياح توزيعي قبل الإطلاق | إدراج حزمة إجهاد الضوضاء والانزياح والفقدان كبوابة قبول آلية قبل النشر |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تقارن `MetricFrame` قبل وبعد `ThresholdOptimizer` ومنحنيات إجهاد الضوضاء والانزياح والفقدان، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/robustness_and_fairness.py --out /tmp/sdc_t02_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_robustness_fairness_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Fairlearn User Guide — Fairness Metrics & Mitigations](https://fairlearn.org/main/user_guide/index.html) — المرجع العملي الرسمي لمكتبة `Fairlearn` وقياس التباين وخوارزميات التخفيف.
- [Fairlearn API — ThresholdOptimizer](https://fairlearn.org/main/api_reference/generated/fairlearn.postprocessing.ThresholdOptimizer.html) — التوثيق الرسمي لمعالجة ما بعد التدريب تحت قيود `equalized_odds` و`demographic_parity`.
- [Interpretable Machine Learning — Christoph Molnar](https://christophm.github.io/interpretable-ml-book/) — مرجع مفتوح لتفسير النماذج وفحص السلوك الشرائحي والمتانة.
- [Kleinberg, Mullainathan & Raghavan — Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807) — الورقة التأسيسية لمبرهنة الاستحالة بين المعايرة وتوازن الأخطاء.
- [Chouldechova — Fair Prediction with Disparate Impact](https://arxiv.org/abs/1703.00056) — الاشتقاق الإحصائي الصريح للمتطابقة الجبرية بين `FPR` و`TPR` و`PPV` ومعدل الأساس.

### شروحات فيديو مختارة (YouTube)
- [A Data Odyssey — Definitions of Fairness in Machine Learning | Equal Opportunity, Equalized Odds & Disparate Impact](https://www.youtube.com/watch?v=c2_ezuAnCrA) *(EN — شرح واضح ودقيق للفروق بين مقاييس العدالة الخوارزمية ومقايضاتها العملية)*.
- [Microsoft Developer — Building Fairer AI Systems with Fairlearn | AI Show](https://www.youtube.com/watch?v=ZpvEY5BaZ8w) *(EN — تطبيق عملي مباشر لتدقيق النماذج وتخفيف التحيز باستخدام مكتبة `Fairlearn`)*.

---

[المحطة السابقة: الاستدلال السببي والتعلّم الآلي السببي](../14-causal-inference-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-forecasting-or-recommendation-benchmark/README.md)
