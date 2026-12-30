[المحطة السابقة: تقدير عدم اليقين والتنبؤ التوافقي](../10b-uncertainty-and-conformal-prediction/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أنظمة التوصية](../12-recommender-systems/README.md)

---

# المحطة 11 — `Time series and forecasting` | السلاسل الزمنية والتنبؤ

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/11-time-series-and-forecasting/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/11-time-series-and-forecasting/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق `Hyndman MASE` الحقيقي و`sMAPE` وخسارة الدبوس `Pinball` وهندسة الميزات السببية + `55 د` مختبر التنبؤ الشامل متعدد السلاسل `Global LightGBM` بعدد `12` سلسلة × `240` يوماً مقابل `SeasonalNaive` و`Holt-Winters` + `40 د` تحدي المتعلّم `# TODO` لبناء مقياس `Hyndman MASE` وفحص التسرب المستقبلي + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 10b — تقدير عدم اليقين والتنبؤ التوافقي](../10b-uncertainty-and-conformal-prediction/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/timeseries_forecasting.py`](examples/timeseries_forecasting.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_time_series_checkpoint.py`](tests/test_time_series_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في التنبؤ الإنتاجي بالطلب اليومي لمتاجر التجزئة وسلاسل الإمداد والطاقة، نادراً ما نتعامل مع سلسلة وحيدة معزولة؛ بل نُدير مئات أو آلاف السلاسل المرتبطة (`Multi-Series Panel`) التي تتأثر بعوامل خارجية معروفة مسبقاً كالعروض الترويجية والعطل الموسمية. هنا يقع خطآن شائعان يدمّران الموثوقية: الأول **تسرّب المستقبل (`Future Target Leakage`)** عبر استخدام نوافذ متحركة غير مزاحة أو متغيرات لاحقة، والثاني **الخلط بين `RelMAE` ومقياس `Hyndman MASE` الحقيقي** بتقسيم خطأ النموذج على خطأ `SeasonalNaive` خارج العينة بدلاً من مقياس التدريب داخل العينة!

> **تمييز منهجي عن المسار `07` (`07/11` تحليل السلاسل الزمنية):** تركّز محطة المسار `07` على **التفكيك التحليلي الاستكشافي** (الاتجاه والموسمية وبقايا `STL` ولوحات الأعمال)، بينما تبني هذه المحطة **محرّك تنبؤ تعلّم آلة شامل متعدد السلاسل (`Global ML Forecaster`)** مع تقييم متدحرج صارم وفترات تنبؤ احتمالية (`q10` و`q50` و`q90`) واختبار آلي لانعدام تسرّب المستقبل.

تبني هذه المحطة لوحة طلب تجزئة واقعية (`12` سلسلة متجر-منتج × `240` يوماً = `2,880` صفاً) بموسمية أسبوعية وسنوية وإشارات عروض وعطل خارجية، وتثبت عملياً ما يلي:
- **تطبيق مقياس `Hyndman MASE` الحقيقي** (المُعايَر بمتوسط الخطأ الموسمي داخل عينة التدريب) إلى جانب `sMAPE` وخسارة الدبوس الكمّية (`Pinball Loss`) وإثبات اختلافه الرياضي والعملي عن `RelMAE`.
- **التحقق المتدحرج عبر الزمن (`Rolling-Origin Backtesting`)** عبر `4` نقاط قطع متوسّعة بأفق `14` يوماً مع ميزات سببية مزاحة بالكامل (`shift(horizon)`) واختبار اضطراب صارم يثبت تساوي الفروق بالقيمة `0.0` عند تعديل المستقبل بمقدار `+10,000`.
- **تدريب نموذج `Global LightGBM` شامل** (`n_jobs=1, verbose=-1`) للتوقّع النقطي والكمّي (`q10` و`q50` و`q90`) يتعلّم من جميع السلاسل معاً ويتفوّق بوضوح على خط أساس **`SeasonalNaive`** والتنعيم الأسي **`Additive Holt-Winters`** في `Hyndman MASE` (`~0.48` مقابل `~1.08` و`~1.11`) وفي خسارة الدبوس الاحتمالية.
- **التأطير الإنتاجي الحديث (`mlforecast` والنماذج التأسيسية للسلاسل الزمنية):** متى تغلّف خطوط `LightGBM` الشاملة بإطار **`mlforecast`**، ومتى تستخدم نماذج تأسيسية مثل **`Chronos-2`** أو **`TimesFM`** في السلاسل الباردة أو عديمة التاريخ!

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **لوحة متعددة السلاسل مع عروض وعطل (`>= 10` سلاسل)** | **`Global LightGBM` (نقطي + كمّي `q10/q50/q90`) مغلّف بإطار `mlforecast`** | استخدم `SeasonalNaive` أو `AutoETS / Holt-Winters` إذا كانت لديك سلسلة وحيدة قصيرة بلا متغيرات خارجية | تدريب مئات نماذج `ARIMA` المنفصلة يدوياً مع تجاهل العروض والعطل |
| **منتجات جديدة بلا تاريخ كافٍ (`Zero-Shot / Cold-Start`)** | **نماذج تأسيسية للسلاسل الزمنية (`Chronos-2` أو `TimesFM`) مع التحقق المتدحرج** | انتقل إلى `Global GBDT` فور توفر تاريخ كافٍ ومتغيرات خارجية غنية وتكلفة استدلال منخفضة على `CPU` | نشر نموذج تأسيسي ثقيل على `GPU` دون مقارنة `Hyndman MASE` ضد `SeasonalNaive` و`LightGBM` |
| **التقييم الزمني الصارم** | **التحقق المتدحرج عبر الزمن (`Rolling-Origin Backtesting`) + `Hyndman MASE` + `Pinball Loss`** | أضف `WAPE` في التجزئة عندما تختلف أحجام المبيعات بين المنتجات بمراتب عشرية | استخدام `K-Fold` العشوائي أو `MAPE` عند وجود أصفار أو خلط `RelMAE` باسم `MASE` |
| **بناء الميزات الزمنية للأفق $H$** | **إزاحة سببية صريحة `shift(H)` لكل تأخير ونافذة متحركة + مصفوفة `Fourier` + متغيرات خارجية معروفة مسبقاً** | استخدم التنبؤ التكراري خطوة بخطوة فقط مع اختبارات تسرب صارمة عند غياب العوامل المستقبلية | حساب `rolling().mean()` دون `shift(H)` أو استخدام `center=True` |

> **متى لا تستخدم نماذج تعلّم الآلة الشاملة أو النماذج التأسيسية للسلاسل الزمنية؟**
> لا تستخدم **`Global LightGBM`** على سلسلة وحيدة قصيرة ذات اتجاه خطي قوي متصاعد خارج نطاق التدريب دون إزالة الاتجاه (`Differencing` / `Detrending`)؛ لأن أشجار القرار لا تستطيع الاستقراء (`Extrapolation`) فوق أعلى قيمة شاهدتها في التدريب! وكذلك لا تستخدم **النماذج التأسيسية (`Chronos-2` / `TimesFM`)** عندما تملك مئات المتغيرات التفسيرية الجدولية الدقيقة (أسعار منافسين، خصومات، مخزون لحظي) وزمن استجابة صارم على `CPU` — ففي هذه الحالة يتفوّق `Global LightGBM` عبر `mlforecast` بدقة أعلى وكلفة تشغيل أقل بكثير.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PANEL["لوحة الطلب (12 سلسلة × 240 يوماً)"] --> FEAT["ميزات سببية shift(H) + Fourier + Promo/Holiday"]
    FEAT --> SPLIT["التحقق المتدحرج عبر الزمن (4 نقاط قطع × أفق 14 يوماً)"]
    SPLIT --> BASE["خطوط الأساس المحلية: SeasonalNaive و Holt-Winters"]
    SPLIT --> GML["نموذج شامل Global LightGBM (نقطي + q10/q50/q90)"]
    BASE --> EVAL["Hyndman MASE + sMAPE + Pinball Loss + فحص انعدام التسرب"]
    GML --> EVAL
```

### 1. مقياس `Hyndman MASE` الحقيقي (غير المخلط بمقياس `RelMAE`)

يعاير مقياس الخطأ المطلق القياسي (**`MASE`** — *Hyndman & Koehler 2006*) خطأ التنبؤ على الأفق $H$ بقسمته على **متوسط الخطأ الموسمي الساذج داخل عينة التدريب التاريخية** (وليس على أفق الاختبار!):

$$\text{MASE} = \frac{\frac{1}{H}\sum_{h=1}^{H} \left|y_{T+h} - \hat{y}_{T+h}\right|}{\frac{1}{T-m}\sum_{t=m+1}^{T} \left|y_t - y_{t-m}\right|}$$

حيث $m$ هو طول الموسم (`7` أيام في البيانات اليومية). يظل المقام ثابتاً ومعرّفاً حتى لو تضمّن أفق الاختبار أصفاراً، بينما يعرّف **`sMAPE`** الخطأ النسبي المتماثل:

$$\text{sMAPE} = \frac{100\%}{H}\sum_{h=1}^{H} \frac{2\left|y_{T+h} - \hat{y}_{T+h}\right|}{|y_{T+h}| + |\hat{y}_{T+h}|}$$

### 2. خسارة الدبوس للتنبؤ الاحتمالي (`Quantile Pinball Loss`)

لتقييم فترات التنبؤ (`q10` و`q50` و`q90`) عند الكمّي $\tau \in (0, 1)$، نطبّق دالة خسارة الدبوس غير المتماثلة على الباقي $u = y - \hat{y}_\tau$:

$$\rho_\tau(u) = \max\!\left(\tau u,\; (\tau - 1) u\right) = \begin{cases} \tau (y - \hat{y}_\tau), & y \ge \hat{y}_\tau \\ (1 - \tau)(\hat{y}_\tau - y), & y < \hat{y}_\tau \end{cases}$$

وهي دالة الخسارة الدقيقة التي يقلّلها `LGBMRegressor(objective="quantile", alpha=tau)`.

---

## 3. أعطال التنبؤ الزمني الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب المستقبل داخل النوافذ المتحركة** | دقة مذهلة في التجارب (`MASE < 0.15`) وانهيار فوري في الإنتاج | حساب `rolling_mean` أو `lag_1` قبل الإزاحة بأفق التنبؤ `shift(H)` | فرض `shift(horizon)` وإجراء اختبار اضطراب المستقبل (`+10,000 -> diff == 0.0`) |
| **2. تسمية `RelMAE` خطأً باسم `MASE`** | يظهر `SeasonalNaive` دائماً مساوياً `1.000` بالضبط في كل طيّة | استخدام خطأ الاختبار في المقام بدلاً من خطأ التدريب الموسمي | تطبيق صيغة `Hyndman MASE` بالمقام التاريخي `tr[m:] - tr[:-m]` |
| **3. تجاهل عدم استقرار الاستقراء في الأشجار** | تسطّح التوقّعات عند أعلى قيمة تاريخية في السلاسل المتصاعدة | الأشجار لا تستقرئ خارج مجال قيم التدريب | دمج اتجاه زمني مع فروق مستهدفة أو استخدام نماذج هجينة مع `mlforecast` |
| **4. تقاطع الكمّيات في التنبؤ الاحتمالي** | يصبح `q10 > q50` أو `q50 > q90` في بعض الأيام المتطرفة | تدريب كل كمّي بمعامل `alpha` مستقل دون ترتيب لاحق | تنظيم عمق الأشجار وفرز مخرجات الكمّيات (`np.sort`) أو تطبيق `CQR` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تعرض توقّع `Global LightGBM` مع مروحة عدم اليقين `q10–q90` وتطوّر `Hyndman MASE` عبر نوافذ التحقق المتدحرج ومقارنة جميع السلاسل (`12` سلسلة)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/timeseries_forecasting.py --out /tmp/sdc_t02_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_time_series_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Hyndman & Athanasopoulos — Forecasting: Principles and Practice (FPP3 — Accuracy & MASE)](https://otexts.com/fpp3/accuracy.html) — المرجع الأكاديمي والتطبيقي المعتمد لتعريف `Hyndman MASE` والتحقق المتدحرج عبر الزمن.
- [Nixtla mlforecast — End-to-End Global ML Forecasting Walkthrough](https://nixtlaverse.nixtla.io/mlforecast/docs/getting-started/end_to_end_walkthrough.html) — الدليل الإنتاجي لتدريب نماذج `LightGBM` الشاملة متعددة السلاسل دون تسرّب.
- [scikit-learn — TimeSeriesSplit Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — التوثيق الرسمي للتقسيم الزمني المتوسّع.
- [Ansari et al. — Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815) — الورقة المرجعية للنماذج التأسيسية للسلاسل الزمنية والتنبؤ الصفري (`Zero-Shot`).

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Time Series Forecasting in Python](https://www.youtube.com/watch?v=fxx_E0ojKrc) *(EN — الأسس التطبيقية للتنبؤ بالسلاسل الزمنية والتقييم الزمني في بايثون)*.
- [Roan Brasil Monteiro — Time Series EP12: How to Evaluate Forecasts Honestly (Walk-Forward Backtesting & MASE)!](https://www.youtube.com/watch?v=goS9TUQQPEM) *(EN — شرح عملي صارم للتحقق المتدحرج عبر الزمن وسبب تفوّق مقياس `Hyndman MASE`)*.

---

[المحطة السابقة: تقدير عدم اليقين والتنبؤ التوافقي](../10b-uncertainty-and-conformal-prediction/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أنظمة التوصية](../12-recommender-systems/README.md)
