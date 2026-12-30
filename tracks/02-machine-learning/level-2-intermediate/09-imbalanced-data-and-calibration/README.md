[المحطة السابقة: التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: قابلية التفسير وتحليل الأخطاء](../10-explainability-and-error-analysis/README.md)

---

# المحطة 09 — `Imbalanced data and calibration` | البيانات غير المتوازنة ومعايرة الاحتمالات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/09-imbalanced-data-and-calibration/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` إزاحة اللوغ-أودز في إعادة المعاينة وتفكيك `Brier` ومخططات الموثوقية ومعايرة `Platt/Isotonic` + `45 د` مختبر بيانات احتيال بنسبة `~2%` مع `CalibratedClassifierCV` و`TunedThresholdClassifierCV` + `35 د` تحدي المتعلّم `# TODO` لبناء تفكيك `Brier` و`ECE` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 08 — التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/imbalanced_calibration.py`](examples/imbalanced_calibration.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_imbalanced_calibration_checkpoint.py`](tests/test_imbalanced_calibration_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في أنظمة كشف الاحتيال المالي والتعثر الائتماني والأعطال النادرة، لا تتجاوز الفئة الإيجابية عادةً **`~2%`** (`~80` حالة إيجابية في `4,000` معاملة). هنا ينزلق الكثيرون نحو فخّين مترابطين: الأول اللجوء التلقائي إلى إعادة أخذ العينات المفرطة (`SMOTE` أو `Oversampling 50/50`) أو ترجيح الفئات الشديد (`class_weight="balanced"`) دون إدراك أن ذلك **يدمّر معايرة الاحتمالات** عبر إزاحة اللوغ-أودز بمقدار $+\ln\frac{\pi_{\text{new}}(1-\pi_{\text{orig}})}{\pi_{\text{orig}}(1-\pi_{\text{new}})} \approx +3.89$؛ فيخبرك النموذج بأن احتمال الاحتيال `45%` بينما المعدل الحقيقي لا يتجاوز `2%`! والثاني ضبط عتبة القرار وتقييمها على نفس طيّة المعايرة (`Threshold Leakage`) مما ينفخ الأداء المبلّغ عنه زيفاً.

تقدّم هذه المحطة البروتوكول الإنتاجي الصارم على بيانات احتيال بنسبة **`~2%`** (`4,000` صف مقسّمة بوضوح إلى `Train / Val / Locked Test`): تشخيص تشوّه الاحتمالات في `class_weight="balanced"` و`SMOTE` نظرياً وعملياً، ثم إعادة المعايرة عبر **`CalibratedClassifierCV`** (`method="sigmoid"` معايرة بلات مقابل `method="isotonic"` مع كشف خطر تخصيص `Isotonic` الزائد عند قلّة الحالات الإيجابية)، وحساب **تفكيك درجة براير الدقيق (`Brier Decomposition: Reliability - Resolution + Uncertainty`)** و**خطأ المعايرة المتوقع (`ECE`)**، وأخيراً ضبط عتبة التكلفة غير المتماثلة حصرياً عبر **`sklearn.model_selection.TunedThresholdClassifierCV`** على طيّات `Train+Val` ثم تقييم الاحتمالات والتكلفة الاقتصادية النهائية على **مجموعة الاختبار المقفلة (`Locked Test`)**.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- بناء مجموعة بيانات احتيال جدولية بنسبة إيجابية **`~2%`** (`4,000` صف، نحو `80` حالة إيجابية) وتقسيمها بوضوح إلى `Train / Val / Locked Test` دون أي تسرّب بين المعايرة وضبط العتبة والاختبار.
- إثبات تشوّه اللوغ-أودز الناجم عن `SMOTE` (`50/50`) و`class_weight="balanced"` مقارنةً بالصيغة النظرية $+\ln\frac{\pi_{\text{new}}(1-\pi_{\text{orig}})}{\pi_{\text{orig}}(1-\pi_{\text{new}})}$ وقياس ارتفاع `Brier` و`ECE`.
- تطبيق **`CalibratedClassifierCV`** (`sigmoid` ضد `isotonic`) وحساب تفكيك `Brier` (`Reliability - Resolution + Uncertainty`) و`ECE` مع إثبات خفض خطأ المعايرة جذرياً على الاختبار المقفل.
- ضبط عتبة التكلفة غير المتماثلة (`FP=1` مقابل `FN=25`) حصرياً عبر **`TunedThresholdClassifierCV`** داخل التحقق المتقاطع لمجموعة `Train+Val`، ثم إثبات خفض التكلفة المتوقّعة على الاختبار المقفل مقارنةً بالعتبة الافتراضية `0.50`.
- معاينة الرسوم التشخيصية المدمجة (`image/png`: مخططات الموثوقية ومنحنى التكلفة مقابل العتبة) واجتياز [`tests/test_imbalanced_calibration_checkpoint.py`](tests/test_imbalanced_calibration_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تدريب `GBDT` على بيانات مختلة (`~1% – 5%`)** | **التدريب على التوزيع الطبيعي + معايرة `Platt (Sigmoid)` + `TunedThresholdClassifierCV`** | استخدم `class_weight="balanced"` فقط إذا تبعته دائماً بمرحلة معايرة صريحة (`CalibratedClassifierCV`) | تطبيق `SMOTE` بشكل أعمى على بيانات جدولية حديثة مع `LightGBM` ثم استخدام الاحتمالات الخام |
| **خوارزمية معايرة الاحتمالات** | **`CalibratedClassifierCV(method="sigmoid")` (`Platt Scaling`)** | انتقل إلى `method="isotonic"` فقط عند توفر آلاف الحالات الإيجابية (`>= 1,000` إيجابي في المعايرة) وشكل تشوّه غير سيغمويدي | استخدام `Isotonic` على عشرات الحالات الإيجابية (يتدرج كالسلم ويخصص زائداً) أو `cv="prefit"` على نفس بيانات التدريب |
| **اختيار عتبة القرار الاقتصادية** | **`TunedThresholdClassifierCV` داخل طيّات `Train+Val` وفق مصفوفة التكلفة** | استخدم عتبة بايز $\tau_{\text{Bayes}} = \frac{C_{FP}}{C_{FP} + C_{FN}}$ مباشرة فقط بعد إثبات `ECE < 0.02` | اختيار العتبة على شريحة الاختبار أو إبقائها على `0.50` عند اختلال `~2%` وتكلفة `FN = 25x` |
| **تقييم جودة الترتيب والمعايرة** | **`PR-AUC` للترتيب + `Brier Decomposition` و`ECE` للمعايرة + `Expected Cost` للأعمال** | أضف `ROC-AUC` كمرجع ثانوي غير حساس للنسبة المئوية فقط | الاحتفاء بقيمة `Accuracy = 98%` على بيانات نسبة إيجابيتها `2%` (نموذج صفري ساذج يحقق `98%`!) |

> **متى لا تستخدم `SMOTE` أو `Isotonic Calibration`؟**
> لا تستخدم **`SMOTE`** مع نماذج التعزيز التدرجي الحديثة (`LightGBM`/`XGBoost`) على البيانات الجدولية إلا بعد إثبات تحسن فعلي على `PR-AUC`؛ ففي أغلب الحالات يشوّه `SMOTE` الاحتمالات القبلية ويخلق نقاطاً مصنّعة خارج التوزيع الحقيقي ولا يتفوّق على التدريب الطبيعي المضبوط العتبة! ولا تستخدم **`Isotonic Regression`** عندما يكون عدد الحالات الإيجابية في شريحة المعايرة صغيراً (`< 500` حالة إيجابية)؛ لأنها دالة غير معلمية حرة الدرجات تلتصق بضوضاء العينة (`Overfitting`) وتُنتج قفزات حادة في التقييم الخارجي مقارنةً بمعايرة `Platt Sigmoid` ذات المعاملَين فقط.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["بيانات احتيال (~2% إيجابي، 4000 صف)"] --> SPL["تقسيم طبقي صارم: Train / Val / Locked Test"]
    SPL --> TV["Train + Val فقط"]
    TV --> CAL["CalibratedClassifierCV (Platt Sigmoid vs Isotonic)"]
    CAL --> THR["TunedThresholdClassifierCV (مصفوفة التكلفة FP=1, FN=25)"]
    THR --> TEST["تقييم واحد نزيه على Locked Test (Brier + ECE + Expected Cost)"]
```

### 1. تحيز اللوغ-أودز الناتج عن إزاحة الاحتمال القبلي (`Prior-Shift Log-Odds Bias`)

عند تعديل نسبة الفئة الإيجابية في التدريب من النسبة الأصلية $\pi_{\text{orig}}$ (مثلاً `0.02`) إلى نسبة مصنّعة $\pi_{\text{new}}$ (مثلاً `0.50` عبر `SMOTE` أو `class_weight="balanced"`)، ينزاح اللوغ-أودز (`Log-Odds`) المتنبأ به بمقدار ثابت وفق قاعدة بايز:

$$\operatorname{logit}\bigl(p_{\text{resampled}}(x)\bigr) = \operatorname{logit}\bigl(p_{\text{true}}(x)\bigr) + \ln\!\left(\frac{\pi_{\text{new}}\,(1 - \pi_{\text{orig}})}{\pi_{\text{orig}}\,(1 - \pi_{\text{new}})}\right)$$

فمثلاً عند الانتقال من `2%` إلى `50%` تبلغ الإزاحة $+3.89$ في فضاء اللوغ-أودز، وهو ما يضخّم الاحتمالات الخام ويدمّر المعايرة.

### 2. معايرة بلات (`Platt Sigmoid Scaling`)

تعيد معايرة بلات ضبط مخرج النموذج $z_i$ عبر انحدار لوجستي أحادي البُعد بمعاملَين $(a, b)$ يُدرّبان خارج الطيّة (`Cross-Fitted`):

$$\hat{p}_{\text{cal}}(x_i) = \sigma(a \, z_i + b) = \frac{1}{1 + \exp\bigl(-(a \, z_i + b)\bigr)}$$

### 3. تفكيك درجة براير (`Murphy's Brier Score Decomposition`) و`ECE`

بتجميع التوقعات في $M$ شريحة احتمال (حجم الشريحة $n_m$ ومتوسط احتمالها $\bar{p}_m$ ومعدلها الفعلي $\bar{y}_m$ مع المعدل الكلي $\bar{y}$)، تتفكك درجة براير بدقة إلى ثلاثة حدود تفسيرية:

$$\text{Brier}_{\text{binned}} = \underbrace{\frac{1}{N}\sum_{m=1}^{M} n_m (\bar{p}_m - \bar{y}_m)^2}_{\text{Reliability (أقل = أفضل)}} - \underbrace{\frac{1}{N}\sum_{m=1}^{M} n_m (\bar{y}_m - \bar{y})^2}_{\text{Resolution (أعلى = أفضل)}} + \underbrace{\bar{y}(1 - \bar{y})}_{\text{Uncertainty (ثابت للبيانات)}}$$

بينما يقيس **خطأ المعايرة المتوقّع (`ECE`)** متوسط الفجوة المطلقة المرجّحة بين الثقة والتكرار الفعلي:

$$\text{ECE} = \sum_{m=1}^{M} \frac{n_m}{N} \left|\bar{y}_m - \bar{p}_m\right|$$

وبمجرد معايرة الاحتمالات بصدق، تصبح **عتبة بايز النظرية المثلى** لتكلفة $C_{FP}$ و$C_{FN}$ هي $\tau_{\text{Bayes}} = \frac{C_{FP}}{C_{FP} + C_{FN}}$.

---

## 3. أعطال عدم التوازن والمعايرة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. ضبط العتبة وتقييمها على نفس طيّة المعايرة** | تكلفة أعمال وردية كاذبة تنهار في الإنتاج | تسرب اختيار العتبة إلى بيانات التقييم | استخدام `TunedThresholdClassifierCV` داخل `Train+Val` وتقييم وحيد على `Locked Test` |
| **2. استخدام احتمالات `SMOTE` أو `class_weight` مباشرة في التسعير** | مبالغة خطيرة في تقدير احتمالات الخطر (`20x` أعلى من الواقع) | إزاحة اللوغ-أودز القبلية غير المصححة | معايرة الاحتمالات عبر `CalibratedClassifierCV(method="sigmoid")` وفحص `ECE` |
| **3. تطبيق `SMOTE` قبل تقسيم `Train / Test`** | تسرّب نسخ مصنّعة متطابقة تقريباً بين التدريب والاختبار | توليد الجيران الاصطناعيين عبر كامل الجدول | حصر أي إعادة معاينة داخل طيّة التدريب فقط دون لمس التحقق أو الاختبار |
| **4. تشغيل `Isotonic` على عشرات الحالات الإيجابية** | تدهور `Brier` خارج العينة وقفزات احتمال غير مستقرة | الإفراط في الملاءمة غير المعلمية لقلة الإيجابيات | اعتماد `Platt Sigmoid` افتراضياً عند ندرة الحالات الإيجابية |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تقارن مخططات الموثوقية (`Reliability Diagrams`) ومنحنى التكلفة مقابل العتبة على الاختبار المقفل وتأثير إزاحة اللوغ-أودز، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/imbalanced_calibration.py --out /tmp/sdc_t02_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_imbalanced_calibration_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Probability Calibration User Guide](https://scikit-learn.org/stable/modules/calibration.html) — المرجع الرسمي لمعايرة `Platt Sigmoid` و`Isotonic` ومخططات الموثوقية و`Brier Score`.
- [scikit-learn — TunedThresholdClassifierCV Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) — الدليل الرسمي لضبط عتبة القرار عبر التحقق المتقاطع دون تسرّب.
- [scikit-learn — Cost-Sensitive Learning & Threshold Tuning](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html) — مثال تطبيقي لتحسين التكلفة الاقتصادية غير المتماثلة.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — ROC and AUC, Clearly Explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(EN — فهم منحنيات العتبات وتأثير تغيير عتبة القرار في التصنيف)*.
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN — تفصيل الأخطاء الموجبة والسالبة الكاذبة وأثرها على الاختلال)*.

---

[المحطة السابقة: التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: قابلية التفسير وتحليل الأخطاء](../10-explainability-and-error-analysis/README.md)
