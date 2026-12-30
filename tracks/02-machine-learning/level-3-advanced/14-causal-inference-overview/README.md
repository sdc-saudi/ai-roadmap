[المحطة السابقة: كشف الشذوذ](../13-anomaly-detection/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المتانة والعدالة في النماذج](../15-robustness-and-fairness/README.md)

---

# المحطة 14 — `Causal inference overview` | مدخل إلى الاستدلال السببي والتعلّم الآلي السببي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/14-causal-inference-overview/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق مقدّر `AIPW` مزدوج المتانة والتعلّم الآلي المزدوج المتعامد `DML` ومنحنى مكسب `Qini` واختبارات التفنيد + `55 د` مختبر البيانات المربكة غير الخطية بعدد `6` متغيرات و`2,400` صف عبر `LightGBM` و`T/X/R-Learner` + `40 د` تحدي المتعلّم `# TODO` لبناء مقدّر `AIPW` وبوتستراب `95% CI` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [محطة صفر 13 — الاحتمالات والإحصاء](../../../../00-station-zero/13-probability-statistics-and-info-theory/README.md) · [المحطة 13 — كشف الشذوذ](../13-anomaly-detection/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/causal_ml_dml_uplift.py`](examples/causal_ml_dml_uplift.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_causal_ml_checkpoint.py`](tests/test_causal_ml_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

التنبؤ الدقيق بالنتيجة $Y$ لا يجيب أبداً عن سؤال التدخّل: **ماذا سيحدث لو منحنا هذا العميل تحديداً قسيمة ولاء أو فعّلنا له ميزة جديدة؟** ففي البيانات الرصدية تدفع **العوامل المُربِكة (`Confounders`)** — مثل التفاعل المسبق والإنفاق التاريخي — العملاء النشطين أصلاً إلى تفعيل الميزة والإنفاق أكثر معاً، فيتضخّم الفرق الساذج `E[Y | T=1] - E[Y | T=0]` إلى أكثر من أربعة أضعاف الأثر السببي الحقيقي (`+18.47` مقابل `+4.04`)!

> **تمييز منهجي عن المسار `07` ([`07/13` الاستدلال السببي لتحليلات الأعمال](../../../07-data-science-analytics/level-3-advanced/13-causal-reasoning-for-analytics/README.md)):** تتناول محطة المسار `07` أسس **تحليلات الأعمال والفرق في الفروقات على بيانات اللوحات (`Business Panel DiD`)**، بينما تتركّز هذه المحطة في مسار تعلّم الآلة حصراً على **التعلّم الآلي السببي الحديث (`Causal Machine Learning`) وتقدير الأثر العلاجي غير المتجانس (`CATE / Uplift`)** عبر `AIPW` و`Double ML` و`X/R-Learner` وفحوص التفنيد (`Refutation Checks`).

يبني مختبر [`examples/causal_ml_dml_uplift.py`](examples/causal_ml_dml_uplift.py) مجموعة بيانات رصدية متعددة الأبعاد (`2,400` صف و`6` خصائص سابقة للمعالجة مع تشويش سببي غير خطي وأثر علاجي فردي غير متجانس $\tau(X)$ معروف الحقيقة)، وينفّذ أربع ركائز إنتاجية متكاملة:
1. **تشخيص الإيجابية والتداخل (`Positivity & Overlap`) + مقدّر `AIPW` مزدوج المتانة بفترات ثقة بوتستراب `95%`:** فحص توزيع درجة الميل $\hat{e}^{(-k)}(X)$ ونسبة القص وحجم العينة الفعّال (`Kish ESS`) وانخفاض فجوة توازن الخصائص (`Max SMD` من `1.003` إلى `0.206`)، مع إثبات استعادة `AIPW` للأثر الحقيقي داخل فترة ثقة `95%` (`+3.95` مقابل `+4.04` الحقيقي).
2. **التعلّم الآلي المزدوج مزيل التحيّز (`Double / Debiased ML — DML`):** تدريب نماذج المضايقة (`LightGBM`) عبر **الملاءمة المتقاطعة خارج الطيّة (`5-Fold Cross-Fitting`)** لتععامد البواقي $\tilde{Y}_i$ و$\tilde{T}_i$ وإزالة تحيّز التنظيم والإفراط في الملاءمة، مع استعادة الأثر الحقيقي بدقة عالية (`+3.91`، فترة ثقة `[+3.56, +4.27]`).
3. **نمذجة الأثر العلاجي الشرطي والاستهداف التفاضلي (`CATE / Uplift`):** مقارنة **`T-Learner`** مقابل **`X-Learner`** و**`R-Learner (DML-CATE)`** على شريحة اختبار مقفلة (`30%`) بمقياس خطأ التقدير الفردي **`PEHE`** ومنحنى مكسب **`Qini AUUC`** (تفوق حاد على الاستهداف العشوائي بقيمة `Qini > +900` وانخفاض `PEHE` من `3.77` في `T-Learner` إلى `1.37` في `X-Learner` و`1.98` في `R-Learner`).
4. **فحوص التفنيد على نهج `DoWhy / EconML` (`Refutation Checks`):**
   - **اختبار المعالجة الوهمية (`Placebo Treatment`):** تبديل المعالجة عشوائياً فيتلاشى الأثر المقدّر إلى `-0.012` مع احتواء فترة الثقة على الصفر.
   - **اختبار المربك العشوائي المشترك (`Random Common Cause`):** إضافة خاصية عشوائية مستقلة فيبقى الأثر المقدّر مستقراً تماماً بانزياح `< 0.07`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تقدير الأثر المتوسط (`ATE`) مع تشويش غير خطي** | **مقدّر `AIPW` مزدوج المتانة أو `DML` متقاطع الطيّات (`Cross-Fitted LightGBM`) + بوتستراب `95% CI`** | استخدم `IPW` الخطي البسيط فقط عندما تكون آلية التخصيص معروفة حرفياً (مثل سجل تجربة مسجّلة) | حساب فرق المتوسطات الخام أو إدخال خصائص حدثت *بعد* المعالجة (`Post-Treatment / Collider Bias`) |
| **تخصيص الحملات والعروض حسب الاستجابة (`CATE / Uplift`)** | **`R-Learner / CausalForestDML` (`EconML`) أو `X-Learner` عند عدم توازن مجموعتي المعالجة والضبط** | استخدم `T-Learner` كخط أساس سريع فقط عندما يكون حجم المجموعتين كبيراً ومتساوياً | استهداف العملاء الأعلى احتمالاً للشراء (`Propensity to Buy`) بدلاً من الأعلى أثراً تفاضلياً (`Uplift`) |
| **التحقق من موثوقية النتيجة قبل القرار المالي** | **فحوص التداخل (`Overlap / ESS`) + توازن `SMD` + تفنيد المعالجة الوهمية والسبب المشترك العشوائي (`DoWhy`)** | أضف تحليل حساسية للتشويش غير المقاس (`E-Value` / `Sensitivity Analysis`) في القرارات التنظيمية والطبية | اعتماد رقم `ATE` نقطي بلا فترة ثقة أو دون فحص ما إذا كان `Propensity` ينهار قرب `0` أو `1` |
| **الربط الإنتاجي في بايثون** | **`DoWhy` (تحديد الرسم السببي والتفنيد) + `EconML` / `DoubleML` (تقدير `DML` و`CATE`)** | طبّق `Cross-Fitted DML` مباشرةً فوق `LightGBM` عند الحاجة إلى خفة الاعتماديات وشفافية الحساب | تشغيل نماذج المضايقة داخل العينة نفسها دون `Cross-Fitting` (يُدخل تحيّز الإفراط في الملاءمة) |

> **متى لا تكفي الملاحظة ويجب تشغيل تجربة A/B؟**
> مهما بلغ تعقيد خوارزميات `AIPW` و`DML` و`EconML`، فإنها تعتمد جميعاً على فرضية **عدم وجود عوامل مُربِكة خفية غير مقاسة (`Unconfoundedness / Ignorability`)** وشرط **التداخل الموجب (`Positivity`: $0 < e(X) < 1$)**. لذلك **لا تعتمد على الاستدلال الرصدي وحده ويجب تشغيل تجربة عشوائية مضبوطة (`A/B Test`)** عندما: (1) يتخذ المستخدم أو النظام قرار المعالجة بناءً على نية خفية أو إشارات خارجية غير مسجّلة في قاعدة البيانات، أو (2) ينعدم التداخل بحيث لا توجد شريحة مقارنة متشابهة لم تتلقَّ المعالجة، أو (3) يكون الأثر المستهدف صغيراً (`< 1%`) مقارنةً بحجم التشويش السببي الكامن؛ فالعشوائية الحقيقية وحدها تضمن تكافؤ العوامل المقاسة وغير المقاسة معاً!

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    OBS["بيانات رصدية (2,400 صف × 6 خصائص + تشويش غير خطي)"] --> CF["ملاءمة متقاطعة 5-Fold لنماذج LightGBM للمضايقة"]
    CF --> OV["تدقيق الإيجابية والتداخل (Overlap · Clipping · Kish ESS · SMD)"]
    CF --> DR["تقدير ATE: AIPW مزدوج المتانة + DML متعامد"]
    OBS --> CATE["نمذجة CATE خارج العينة: T-Learner · X-Learner · R-Learner"]
    DR --> REF["فحوص التفنيد: Placebo Treatment + Random Common Cause"]
    CATE --> QINI["تقييم PEHE ومنحنى مكسب Qini AUUC"]
```

### 1. المقدّر مزدوج المتانة (`Doubly Robust AIPW Estimator`)

يجمع مقدّر **`AIPW`** (`Augmented Inverse Probability Weighting`) بين نموذجي النتيجة المتوقعة $\hat{\mu}_1^{(-k)}(X)$ و$\hat{\mu}_0^{(-k)}(X)$ ونموذج درجة الميل $\hat{e}^{(-k)}(X)$ المدرّبين خارج الطيّة:

$$\hat{\psi}_i^{\text{AIPW}} = \hat{\mu}_1^{(-k)}(X_i) - \hat{\mu}_0^{(-k)}(X_i) + \frac{T_i\!\left(Y_i - \hat{\mu}_1^{(-k)}(X_i)\right)}{\hat{e}^{(-k)}(X_i)} - \frac{(1 - T_i)\!\left(Y_i - \hat{\mu}_0^{(-k)}(X_i)\right)}{1 - \hat{e}^{(-k)}(X_i)}$$

ويكون $\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^{n} \hat{\psi}_i^{\text{AIPW}}$ متسقاً إحصائياً إذا كان **أحد** النموذجين (درجة الميل أو النتيجة) محدداً بدقة، مع تباين مقارب مثالي وبوتستراب مباشر على درجات التأثير $\hat{\psi}_i$.

### 2. التعلّم الآلي المزدوج (`Double / Debiased Machine Learning — Robinson Partialling-Out`)

لإزالة تحيّز التنظيم الناتج عن استخدام خوارزميات غير خطية مثل `LightGBM`، نستخرج بواقي النتيجة وبواقي المعالجة خارج الطيّة:

$$\tilde{Y}_i = Y_i - \hat{g}^{(-k)}(X_i), \qquad \tilde{T}_i = T_i - \hat{m}^{(-k)}(X_i), \qquad \hat{\theta}_{\text{DML}} = \frac{\sum_{i=1}^{n} \tilde{T}_i \tilde{Y}_i}{\sum_{i=1}^{n} \tilde{T}_i^2}$$

وتحقّق هذه المعادلة شرط **التعامد النيماني (`Neyman Orthogonality`)**؛ فلا تؤثر أخطاء الدرجة الأولى في نماذج المضايقة على اتساق تقدير $\hat{\theta}_{\text{DML}}$ أو صلاحية فترة الثقة.

### 3. خسارة `R-Learner` وتقييم منحنى مكسب `Qini` (`CATE / Uplift`)

في **`R-Learner / DML-CATE`** نقدّر الدالة غير المتجانسة $\hat{\tau}(X)$ بتصغير الخسارة المرجّحة بمربّع بواقي المعالجة:

$$\hat{\tau} = \arg\min_{\tau} \sum_{i=1}^{n} \tilde{T}_i^2 \left(\frac{\tilde{Y}_i}{\tilde{T}_i} - \tau(X_i)\right)^2$$

ولترتيب المستخدمين من الأعلى أثراً تفاضلياً إلى الأدنى على شريحة الاختبار، يحسب **منحنى `Qini`** المكسب التراكمي الإضافي عند استهداف أول $k$ مستخدماً:

$$G_{\text{Qini}}(k) = \sum_{i \le k,\, T_i = 1} Y_i - \left(\frac{N_{1,k}}{N_{0,k}}\right) \sum_{i \le k,\, T_i = 0} Y_i$$

ويقيس **معامل `Qini AUUC`** المساحة الصافية بين منحنى النموذج وخط الاستهداف العشوائي.

---

## 3. أعطال التعلّم الآلي السببي الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. غياب الملاءمة المتقاطعة (`No Cross-Fitting`)** | انزياح تقدير `DML` وتضييق زائف لفترات الثقة | استخدام بواقي `LightGBM` المحسوبة داخل عينة التدريب نفسها | فرض `K-Fold Cross-Fitting` لكل نماذج المضايقة $\hat{g}$ و$\hat{m}$ و$\hat{\mu}$ |
| **2. انهيار الإيجابية والتداخل (`Positivity Violation`)** | تضخّم التباين وهبوط `Kish ESS` إلى `< 10%` من العينة | درجات ميل قريبة جداً من `0` أو `1` تُضخّم الأوزان `1 / e(X)` | فحص هيستوغرام التداخل وتقييد القص `[0.05, 0.95]` أو حصر الاستدلال على منطقة التداخل |
| **3. التشويش السببي غير المقاس (`Unmeasured Confounding`)** | تقدير سببي لا يصمد أمام المراجعة أو يتناقض مع تجربة لاحقة | غياب متغير مؤثر مشترك في القرار والنتيجة من البيانات | تنفيذ فحوص التفنيد وتصميم تجربة `A/B` محكومة متى أمكن |
| **4. تقييم `Qini` على بيانات تدريب `CATE`** | منحنى `Qini` مبالغ فيه ينهار عند إطلاق الحملة الفعلية | تدريب `T/X/R-Learner` وتقييم ترتيب الاستهداف على العينة نفسها | فصل شريحة اختبار مقفلة (`30%`) لتقييم `PEHE` و`Qini AUUC` خارج العينة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تعرض هيستوغرام تداخل درجة الميل ومخطط فترات ثقة `ATE` والتفنيد ومنحنيات `Qini` للنماذج الثلاثة، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/causal_ml_dml_uplift.py --out /tmp/sdc_t02_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_causal_ml_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Python Causality Handbook — Matheus Facure](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) — كتاب تطبيقي مفتوح يغطي `AIPW` و`Double ML` و`CATE / Uplift` و`Qini` بلغة بايثون.
- [Brady Neal — Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course) — مساق منهجي مفتوح في الرسوم السببية والنتائج المحتملة والتعلّم الآلي السببي.
- [DoWhy Documentation (PyWhy)](https://www.pywhy.org/dowhy/v0.11.1/) — المرجع العملي لنمذجة الرسوم السببية وفحوص التفنيد (`Placebo` و`Random Common Cause`).
- [Microsoft EconML Documentation](https://econml.azurewebsites.net/) — التوثيق الرسمي لتقدير الأثر غير المتجانس عبر `DML` و`DRLearner` و`CausalForestDML`.
- [Chernozhukov et al. — Double/Debiased Machine Learning for Treatment and Structural Parameters](https://arxiv.org/abs/1608.00060) — الورقة التأسيسية لتعامد نيمان والملاءمة المتقاطعة (`Cross-Fitting`).

### شروحات فيديو مختارة (YouTube)
- [Mahbub — Double Machine Learning Explained Simply | Causal Inference](https://www.youtube.com/watch?v=8sOm_UZ0BQc) *(EN — شرح بصري واضح لآلية تفريغ البواقي والتعامد في التعلّم الآلي المزدوج `DML`)*.
- [Microsoft Research — Demo: Enabling End-to-End Causal Inference at Scale (DoWhy + EconML)](https://www.youtube.com/watch?v=7z7jUF4Clok) *(EN — عرض تطبيقي لربط التحديد السببي والتفنيد مع تقدير `CATE` في بيئة `DoWhy + EconML`)*.

---

[المحطة السابقة: كشف الشذوذ](../13-anomaly-detection/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المتانة والعدالة في النماذج](../15-robustness-and-fairness/README.md)
