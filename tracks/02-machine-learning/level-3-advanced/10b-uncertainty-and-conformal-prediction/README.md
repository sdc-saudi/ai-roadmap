[المحطة السابقة: مشروع المستوى المتوسط](../../level-2-intermediate/project-benchmark-3-models-tuning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md)

---

# المحطة 10b — `Uncertainty quantification & conformal prediction` | تقدير عدم اليقين والتنبؤ التوافقي

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/10b-uncertainty-and-conformal-prediction/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/10b-uncertainty-and-conformal-prediction/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` اشتقاق القابلية للتبادل والتكميم التوافقي المحدود العينة و`CQR` و`APS/LAC` وموندريان + `50 د` مختبر الانحدار متغاير التباين وتصنيف المجموعات التكيفية عبر `MAPIE v1` و`LightGBM` + `35 د` تحدي المتعلّم `# TODO` لبناء تكميم موندريان + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط](../../level-2-intermediate/project-benchmark-3-models-tuning/README.md) · [المحطة 09 — البيانات غير المتوازنة ومعايرة الاحتمالات](../../level-2-intermediate/09-imbalanced-data-and-calibration/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/conformal_prediction_lab.py`](examples/conformal_prediction_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_conformal_prediction_checkpoint.py`](tests/test_conformal_prediction_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنتج نماذج التعلّم الآلي القياسية توقّعاً نقطياً واحداً (`Point Estimate`) مثل «سعر العقار = 1.42 مليون» أو «الفئة = A»، لكنها تخفي السؤال الأهم في أنظمة المخاطر والتسعير والقرار الطبي: **ما مدى عدم اليقين الفعلي في هذا التوقّع الفردي؟** الأسوأ أن الفترات المبنية على افتراض التوزيع الطبيعي المتجانس (`Gaussian Homoscedastic`) أو الاعتماد على احتمالات `Softmax` الخام تنهار فور ظهور تباين متغيّر مع المدخلات (`Heteroscedasticity`) أو شرائح أقلية عالية الضوضاء.

يحلّ **التنبؤ التوافقي (`Conformal Prediction`)** هذه المعضلة بضمان رياضي خالٍ من افتراض التوزيع (`Distribution-Free`) ومضبوط في العينات المحدودة (`Finite-Sample`) لأي نموذج صندوق أسود (`LightGBM` أو شبكة عصبية) دون إعادة تدريب، عبر فصل صارم إلى ثلاث شرائح منعدمة التداخل (`Train / Calibration / Test`). تبني هذه المحطة المختبر التطبيقي الكامل باستخدام **`MAPIE v1`** و**`LightGBM`** وتتحقق رقمياً مما يلي:
- **الانحدار التوافقي المنقسم (`Split Conformal Regression`) مقابل التكميم التوافقي التكيّفي (`CQR`):** إثبات تحقيق كلا الأسلوبين تغطية تجريبية $\ge 1 - \alpha$ (`90%`) على بيانات جدولية متغايرة التباين (`3,800` صف)، مع إثبات أن **`CQR`** عبر `LGBMRegressor(objective="quantile")` يولّد فترات أضيق بوضوح في مناطق الضوضاء المنخفضة (`~36%` أضيق) وأوسع تكيّفياً في المناطق المتقلّبة.
- **التصنيف التوافقي متعدد الفئات (`LAC` و`APS`):** بناء مجموعات تنبؤية مضمونة التغطية $\ge 1 - \alpha$ عبر `SplitConformalClassifier`، وإثبات توليد مجموعات أحادية واثقة ($|\hat{C}(x)| = 1$) للعينات الواضحة مقابل مجموعات متعددة أو امتناع منضبط ($|\hat{C}(x)| \ge 2$) قرب الحدود الملتبسة.
- **التغطية الشرطية للمجموعات (`Mondrian Conformal Prediction`):** إثبات أن الضمان الهامشي (`Marginal Coverage`) قد يخفي **نقص تغطية حاداً** على شريحة أقلية متقلّبة (`~68%` بدلاً من `90%`)، ثم استعادة التغطية $\ge 90\%$ لكل شريحة على حدة عبر معايرة كمّيات موندريان المستقلة لكل مجموعة.
- **التحقق الهندسي والتشخيص البصري:** مطابقة الكمّي التوافقي النظري مع `MAPIE v1` بدقة آلة (`< 1e-9`)، ومعاينة الرسوم المدمجة (`image/png`) واجتياز [`tests/test_conformal_prediction_checkpoint.py`](tests/test_conformal_prediction_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **انحدار جدولي متغاير التباين** | **`CQR` عبر `MAPIE v1` (`ConformalizedQuantileRegressor` + `LightGBM` كمّي)** | استخدم `SplitConformalRegressor` البسيط إذا كان التباين شبه ثابت أو كانت الكلفة الحسابية مقيدة بنموذج واحد فقط | استخدام فترات $\hat{y} \pm 1.96\,\hat{\sigma}$ الخطية تحت تباين متغيّر أو ذيول ثقيلة |
| **تصنيف متعدد الفئات مع قرار امتناع (`Abstention`)** | **`SplitConformalClassifier` بدرجة `APS` لتكيّف الحدود أو `LAC` لأصغر حجم متوسط** | أضف تنظيم `RAPS` عند وجود عشرات أو مئات الفئات لتقليص ذيول الاحتمالات الضعيفة | اتخاذ قرار آلي على أعلى فئة `argmax` عندما ينتمي المثال لمنطقة التباس عالية |
| **مخاطر غير متكافئة بين الشرائح أو المناطق** | **`Mondrian Conformal Prediction` (معايرة كمّي مستقل لكل شريحة حرجة)** | اكتفِ بالتغطية الهامشية إذا كانت الشرائح متقاربة التباين ولا توجد متطلبات عدالة شرائحية | الاكتفاء بالتغطية الكلية (`90%`) بينما تهبط تغطية شريحة أقلية حساسة إلى `65%` |
| **تخصيص شريحة المعايرة (`Calibration Split`)** | **شريحة `Calibration` مستقلة (`500` – `2,000` عينة) منفصلة كلياً عن `Train` و`Test`** | استخدم `Cross-Conformal` (`CV+`) فقط عندما يكون إجمالي البيانات صغيراً جداً (`< 800` صف) | حساب درجات عدم التوافق على بيانات التدريب نفسها (`Calibration Leakage` يدمّر التغطية) |

> **متى لا تستخدم التنبؤ التوافقي (خرق القابلية للتبادل / Shift)؟**
> يرتكز الضمان الرياضي للتنبؤ التوافقي القياسي على **شرط القابلية للتبادل (`Exchangeability`)** بين بيانات المعايرة وبيانات الاختبار المستقبلية. لذلك **لا تعتمد على `Split Conformal` القياسي بصورته الثابتة** عند وجود انزياح توزيعي حاد (`Covariate Shift` أو `Concept Drift`) أو تسلسل زمني غير مستقر (`Non-Stationary Time Series`) دون توسيع مخصص مثل **التنبؤ التوافقي الموزون بأرجحية الكثافة (`Weighted Conformal`)** أو **التنبؤ التوافقي التكيّفي (`ACI` / `EnbPI`)** الذي يحدّث $\alpha_t$ ديناميكياً عبر الزمن! كما لا يغني التنبؤ التوافقي عن جودة النموذج الأساسي؛ فنموذج ضعيف سيبقى «مضمون التغطية» لكن عبر فترات عريضة عديمة الفائدة تشغيلّياً.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["بيانات جدولية منفصلة (Train / Cal / Test)"] --> TR["تدريب النموذج الأساسي على Train فقط"]
    TR --> CAL["حساب درجات عدم التوافق s_i على Cal"]
    CAL --> Q["استخراج الكمّي المحدود العينة q_{1-alpha}"]
    Q --> REG["انحدار: Split ثابت مقابل CQR تكيّفي"]
    Q --> CLF["تصنيف: LAC و APS (مجموعات أحادية أو امتناع)"]
    Q --> MON["موندريان: كمّي مستقل q_{1-alpha}^{(g)} لكل شريحة"]
```

### 1. الكمّي التوافقي وضمان التغطية المحدود العينة (`Finite-Sample Exchangeability`)

بفرض أن أزواج المعايرة $\{(X_i, Y_i)\}_{i=1}^{n}$ والنقطة المستقبلية $(X_{n+1}, Y_{n+1})$ **قابلة للتبادل (`Exchangeable`)**، نحسب درجة عدم التوافق $s_i = s(X_i, Y_i)$ على شريحة المعايرة فقط ونستخرج الكمّي المصحَّح للعينة المحدودة:

$$\hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{s_i\}_{i=1}^{n};\; \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)$$

عندئذٍ يتحقق ضمان التغطية الهامشي الدقيق دون أي افتراض حول توزيع البيانات (وإذا كانت الدرجات مستمرة بلا تطابقات تقريباً يتحقق الحد الأعلى أيضاً):

$$1 - \alpha \le \mathbb{P}\!\left(Y_{n+1} \in \hat{C}(X_{n+1})\right) \le 1 - \alpha + \frac{1}{n+1}$$

### 2. الانحدار التوافقي المنقسم مقابل التكميم التوافقي التكيّفي (`Split` vs. `CQR`)

- في **`Split Conformal Regression`** تكون درجة عدم التوافق هي الباقي المطلق $s_i = |y_i - \hat{f}(x_i)|$، فتنتج فترة بعرض ثابت $2\hat{q}_{1-\alpha}$ لجميع العينات: $\hat{C}_{\text{split}}(x) = [\hat{f}(x) - \hat{q}_{1-\alpha},\; \hat{f}(x) + \hat{q}_{1-\alpha}]$.
- في **`Conformalized Quantile Regression (CQR)`** ندرّب نموذجي كمّيات $\hat{q}_{\alpha/2}(x)$ و$\hat{q}_{1-\alpha/2}(x)$ (`LGBMRegressor(objective="quantile")`) على `Train`، ثم نعاير درجة عدم التوافق الموقّعة على `Cal`:

$$s_i^{\text{CQR}} = \max\!\left(\hat{q}_{\alpha/2}(x_i) - y_i,\; y_i - \hat{q}_{1-\alpha/2}(x_i)\right), \qquad \hat{C}_{\text{CQR}}(x) = \left[\hat{q}_{\alpha/2}(x) - \hat{q}_{1-\alpha}^{\text{CQR}},\; \hat{q}_{1-\alpha/2}(x) + \hat{q}_{1-\alpha}^{\text{CQR}}\right]$$

فيضيق العرض تلقائياً حيث الضوضاء منخفضة ويتسع حيث الضوضاء مرتفعة، مع الاحتفاظ بنفس الضمان الرياضي للتغطية!

### 3. التصنيف التوافقي (`LAC` و`APS`) وتعميم موندريان الشرائحي (`Mondrian`)

- في **`LAC`** نستخدم $s_i = 1 - \hat{p}(y_i \mid x_i)$، بينما يجمع **`APS` (`Adaptive Prediction Sets`)** الاحتمالات المرتّبة تنازلياً حتى الوصول إلى الفئة الصحيحة $y_i$ فيعكس عدم اليقين الفعلي عند الحدود الملتبسة بمجموعات متعددة ($|\hat{C}(x)| \ge 2$).
- في **`Mondrian Conformal Prediction`** نعاير كمّياً مستقلاً $\hat{q}_{1-\alpha}^{(g)}$ داخل كل مجموعة فرعية $g \in \mathcal{G}$ باستخدام حجم شريحتها $n_g$، فيتحقق الضمان الشرطي $\mathbb{P}(Y_{n+1} \in \hat{C}_g(X_{n+1}) \mid G_{n+1} = g) \ge 1 - \alpha$ لكل شريحة على حدة.

---

## 3. أعطال التنبؤ التوافقي الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب المعايرة (`Calibration Leakage`)** | تغطية مثالية على المعايرة وهبوط حاد (`< 75%`) على الاختبار | حساب درجات عدم التوافق على نفس بيانات التدريب | عزل `Train` و`Cal` و`Test` بفهرسة منفصلة والتحقق من انعدام التقاطع |
| **2. ثبات عرض الفترة رغم تغاير التباين** | فترات مفرطة الاتساع في الحالات السهلة وناقصة التغطية في الحالات المتقلّبة | الاعتماد على `Split Conformal` بالباقي المطلق الخام فقط | الانتقال إلى `CQR` باستخدام `ConformalizedQuantileRegressor` |
| **3. نقص تغطية شريحة أقلية متقلّبة** | تغطية إجمالية `90%` مع هبوط تغطية شريحة حساسة إلى `~68%` | الضمان الهامشي يسمح بتعويض شريحة ضعيفة بأخرى مفرطة التغطية | تطبيق معايرة موندريان المستقلة لكل شريحة (`Mondrian Quantiles`) |
| **4. تدهور التغطية مع مرور الزمن في الإنتاج** | هبوط تدريجي للتغطية الشهرية أسفل $1 - \alpha$ | انزياح توزيعي أو غير استقرار زمني يخرق القابلية للتبادل | مراقبة التغطية المتدحرجة وإعادة المعايرة الدورية أو اعتماد `ACI` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تقارن عرض فترات `Split` مقابل `CQR` وتوزيع أحجام مجموعات `APS/LAC` واستعادة موندريان لتغطية الشرائح، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/conformal_prediction_lab.py --out /tmp/sdc_t02_s10b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_conformal_prediction_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [MAPIE Official Documentation (v1)](https://mapie.readthedocs.io/en/stable/) — التوثيق الرسمي لمكتبة `MAPIE` لتقدير فترات ومجموعات التنبؤ التوافقي فوق `scikit-learn` و`LightGBM`.
- [Angelopoulos & Bates — A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511) — الدليل المرجعي الشامل للتنبؤ التوافقي و`APS` و`Mondrian` وفحص القابلية للتبادل.
- [Romano, Patterson & Candès — Conformalized Quantile Regression (CQR)](https://arxiv.org/abs/1905.03222) — الورقة التأسيسية لخوارزمية `CQR` للفترات التكيّفية تحت تغاير التباين.

### شروحات فيديو مختارة (YouTube)
- [Anastasios Nikolas Angelopoulos — A Tutorial on Conformal Prediction](https://www.youtube.com/watch?v=nql000Lu_iE) *(EN — شرح متكامل من مؤلف الدليل المرجعي لآلية القابلية للتبادل والكمّي التوافقي ومجموعات التنبؤ)*.
- [Professor Py: AI Foundations — Conformal Prediction: Get Reliable Uncertainty with MAPIE in Python](https://www.youtube.com/watch?v=3j8Z_6rR1gM) *(EN — تطبيق عملي مباشر لبناء فترات تنبؤ مضمونة التغطية باستخدام `MAPIE` في بايثون)*.

---

[المحطة السابقة: مشروع المستوى المتوسط](../../level-2-intermediate/project-benchmark-3-models-tuning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md)
