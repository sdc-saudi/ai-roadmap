[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة التالية: تقسيم البيانات ومنع تسرّب البيانات](../02-dataset-splits-and-leakage/README.md)

---

# المحطة 01 — `Problem framing & ML workflow` | صياغة المشكلة وسير عمل تعلّم الآلة

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/01-problem-framing-and-ml-workflow/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/01-problem-framing-and-ml-workflow/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` صياغة المشكلة وعقد نقطة التنبؤ + `30 د` تنفيذ مقارنة `Dummy` و`Clean` و`Leaky` في الدفتر + `20 د` تحدي `# TODO` لعتبة القيمة الصافية + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [محطة صفر: Python وNumPy وPandas وأساسيات الرياضيات](../../../../00-station-zero/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ml_workflow_framing.py`](examples/ml_workflow_framing.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_problem_framing_checkpoint.py`](tests/test_problem_framing_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لا تفشل أغلب مشاريع تعلّم الآلة الإنتاجية بسبب ضعف الخوارزمية، بل بسبب **خلل في صياغة المشكلة نفسها**: تدريب نموذج لمسألة تحلها قاعدة حتمية بسيطة، أو تحسين مقياس تقييم منفصل عن القيمة المالية الفعلية للأعمال، أو الأخطر من ذلك — **تسلل خصائص ما بعد النتيجة (`Post-Outcome Leakage`)** إلى جدول التدريب. في قواعد البيانات التاريخية، غالباً ما توجد أعمدة مثل `retention_coupon_issued` (قسيمة استبقاء صدرت بعد طلب الإلغاء) أو `post_churn_collection_calls` (مكالمات تحصيل بعد التعثر)؛ هذه الأعمدة ترفع `PR-AUC` في التقييم التاريخي إلى `0.99+` ثم تختفي تماماً لحظة التنبؤ الحية في الإنتاج، فينهار النموذج فوراً ويحقق خسارة مالية مساوية لعدم اتخاذ أي إجراء.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- فرض عقد صياغة صارم عبر `Pydantic v2` (`ProblemSpec` و`PredictionPointContract` و`BusinessCostModel`) يربط مؤشر الأعمال (`Expected Net Value`) بمقياس التقييم دون اتصال (`PR-AUC` و`Log-Loss`) ويرفض تلقائياً أي ميزة تظهر بعد لحظة التنبؤ ($t > 0$).
- استبدال النماذج الوهمية بتجربة حقيقية عبر `scikit-learn` على بيانات اشتراكات (`840` حساباً) تقارن `DummyClassifier(strategy="most_frequent")` ضد `Pipeline([StandardScaler(), LogisticRegression()])` النظيف ضد `Pipeline` متسرّب.
- إثبات الانهيار الإنتاجي كمياً وبصرياً: هبوط `PR-AUC` للنموذج المتسرّب من `~0.99` على بيانات التحقق التاريخية إلى `~0.43` عند تصفير أعمدة ما بعد النتيجة في الإنتاج (أقل بكثير من النموذج النظيف `~0.69`)، وهبوط صافي القيمة التجارية إلى مستوى الخسارة.
- اجتياز جميع اختبارات [`tests/test_problem_framing_checkpoint.py`](tests/test_problem_framing_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| القرار الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **خط الأساس الإلزامي قبل أي نموذج** | **`DummyClassifier` + قاعدة أعمال بسيطة** تقاس بنفس دالة التكلفة (`BusinessCostModel`) | في مسائل الانحدار استخدم `DummyRegressor(strategy="median")` أو التوقع الزمني السابق (`Naive Lag`) | قياس نموذج معقد بمعزل عن خط أساس أو عرض `Accuracy` على فئات مختلة (`80/20`) |
| **حوكمة لحظة التنبؤ (`Prediction Point`)** | **عقد `Pydantic v2` (`PredictionPointContract`)** يوثّق طابع توفر كل ميزة نسبةً للحظة التنبؤ ($t \le 0$) | عند توفر مستودع خصائص زمني (`Feature Store`) استخدم ربطاً زمنياً صارماً (`ASOF Join`) بالتوازي مع العقد | سحب لقطة حديثة (`Current Snapshot`) من جدول الإنتاج لبناء خصائص تاريخية |
| **النموذج الأول القابل للشحن (`First Shipped Model`)** | **`Pipeline([StandardScaler(), LogisticRegression()])`** بمعايرة احتمالية وخسارة `Log-Loss` | انتقل إلى `LightGBM`/`CatBoost` فقط بعد ثبات عقد البيانات وتفوق النموذج الخطي على خط الأساس | القفز مباشرةً إلى شبكات عميقة أو `AutoML` قبل إثبات سلامة التسمية (`Label`) والخصائص |
| **تحويل الاحتمال إلى قرار أعمال** | **عتبة بايز الحساسة للتكلفة $\tau^*$** المشتقة من مصفوفة الربح والخسارة | إذا كانت السعة التشغيلية محدودة (`Top-K` مكالمات يومياً)، رتّب العملاء بالاحتمال المعاير وخذ أعلى `K` | استخدام العتبة الافتراضية `0.50` آلياً عندما تكون تكلفة الخطأ السالب أضعاف تكلفة الخطأ الموجب |

> **متى لا تستخدم التعلم الآلي أصلاً؟**
> لا تستخدم تعلّم الآلة إذا كان القرار محكوماً بقاعدة قانونية أو محاسبية حتمية لا تتغير (مثل حساب ضريبة القيمة المضافة أو استحقاق الخصم الثابت)، أو إذا لم تتوفر بيانات تاريخية موثوقة مسجلة عند **نقطة التنبؤ الفعلية**، أو إذا كانت تكلفة بناء النموذج وصيانته ومراقبة انزياحه تتجاوز العائد المالي المتوقع من التفوق على قاعدة استدلالية بسيطة. في هذه الحالات، القاعدة البرمجية الصريحة أسرع وأرخص وأسهل في التدقيق.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    KPI["هدف الأعمال (Expected Net Value SAR)"] --> Q{"هل القاعدة الحتمية تكفي؟"}
    Q -- "نعم" --> RULE["قاعدة برمجية صريحة (No ML)"]
    Q -- "لا" --> CONTRACT["عقد Pydantic v2 (ProblemSpec + PredictionPoint)"]
    CONTRACT --> DUMMY["خط أساس DummyClassifier"]
    DUMMY --> CLEAN["Clean Pipeline (Pre-Prediction Features Only)"]
    CLEAN --> THRESH["عتبة بايز الحساسة للتكلفة tau*"]
```

### 1. ربط مصفوفة القرار بصافي القيمة المتوقعة وعتبة بايز ($\tau^*$)

بفرض أن مكسب التدخل الصحيح على عميل معرض للمغادرة هو $v_{\text{TP}} > 0$، وتكلفة التدخل غير الضروري هي $c_{\text{FP}} \le 0$، وخسارة تفويت عميل مغادر هي $c_{\text{FN}} \le 0$، وقيمة التجاهل الصحيح هي $v_{\text{TN}} = 0$، فإن متوسط القيمة الصافية لكل عميل عند عتبة قرار $\tau$ يساوي:

$$\mathbb{E}[V(\tau)] = \frac{1}{N}\Bigl(\text{TP}(\tau)\cdot v_{\text{TP}} + \text{FP}(\tau)\cdot c_{\text{FP}} + \text{FN}(\tau)\cdot c_{\text{FN}} + \text{TN}(\tau)\cdot v_{\text{TN}}\Bigr)$$

يكون التدخل رابحاً لعميل احتمالية مغادرته المقدّرة $p = P(y = 1 \mid \mathbf{x})$ فقط عندما تتجاوز القيمة المتوقعة للتدخل القيمة المتوقعة لعدم التدخل:

$$p \cdot v_{\text{TP}} + (1 - p) \cdot c_{\text{FP}} \ge p \cdot c_{\text{FN}} + (1 - p) \cdot v_{\text{TN}}$$

وبحل المتراجحة بالنسبة للاحتمال $p$ نحصل على **العتبة المثلى وفق نظرية قرار بايز**:

$$\tau^* = \frac{v_{\text{TN}} - c_{\text{FP}}}{(v_{\text{TP}} - c_{\text{FN}}) + (v_{\text{TN}} - c_{\text{FP}})}$$

في مثال هذه المحطة ($v_{\text{TP}} = 220$ ريالاً، و$c_{\text{FP}} = -40$ ريالاً، و$c_{\text{FN}} = -120$ ريالاً)، تهبط العتبة المثلى إلى $\tau^* = \frac{40}{340 + 40} \approx 0.1053$ بدلاً من `0.50` الاعتباطية؛ لأن خسارة تفويت عميل تفوق بكثير تكلفة تواصل استباقي واحد.

### 2. لماذا نقيس `Log-Loss` بجانب `PR-AUC` في التقييم الأولي؟

لأن العتبة المثلى $\tau^*$ تفترض أن الاحتمالات المتوقعة $\hat{p}_i$ **معايرةً صدقاً** لا مجرد ترتيب عشوائي؛ وتقيس دالة خسارة الانتروبي المتقاطع الثنائي (`Binary Log-Loss`) جودة المعايرة الاحتمالية مباشرةً:

$$\mathcal{L}_{\text{BCE}}(y, \hat{p}) = -\frac{1}{N} \sum_{i=1}^{N} \Bigl[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Bigr]$$

عندما يتسرّب عمود ما بعد النتيجة إلى النموذج ثم يختفي في الإنتاج (فيأخذ القيمة `0`)، لا ينخفض `PR-AUC` فحسب، بل تنهار المعايرة وترتفع خسارة `Log-Loss` بشدة فتنزلق جميع التوقعات تحت $\tau^*$ ويتعطل قرار الأعمال تماماً.

---

## 3. أعطال صياغة المشكلة الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب خصائص ما بعد النتيجة (`Post-Outcome Leakage`)** | `PR-AUC = 0.99` في المختبر ثم انهيار كامل في الإنتاج (`F1 = 0.0`) | إدخال أعمدة تُسجَّل بعد الحدث مثل قسيمة الاستبقاء أو مكالمات التحصيل | فرض `PredictionPointContract` يتحقق من `minutes_relative_to_prediction <= 0` لكل عمود |
| **2. استخدام عتبة `0.50` لمشكلة غير متماثلة التكلفة** | تفويت معظم العملاء عالي الخطورة وخسارة صافي الإيراد رغم جودة النموذج | فصل اختيار العتبة عن مصفوفة التكاليف `BusinessCostModel` | اشتقاق العتبة المثلى $\tau^*$ من دالة التكلفة ومعايرة الاحتمالات |
| **3. تقييم الفئات المختلة بمقياس `Accuracy` فقط** | يبدو `DummyClassifier` بدقة `78%` وكأنه ناجح وهو لا يكتشف أي عميل مغادر | هيمنة الفئة السالبة تغطي فشل الاستدعاء (`Recall = 0`) | اعتماد `PR-AUC` و`Log-Loss` وصافي القيمة المالية `Expected Net Value` |
| **4. ضبابية أفق التسمية (`Label Horizon`)** | تداخل التسميات بين نوافذ متتالية وتضارب تعريف الحدث الإيجابي | غياب تحديد صريح لعدد أيام أفق التسمية (`label_horizon_days`) | تثبيت `prediction_point` و`label_horizon_days` إلزامياً في `ProblemSpec` |
| **5. بناء نموذج قبل التحقق من خط الأساس** | إنفاق أسابيع هندسية على نظام معقد أضعف من قاعدة بسيطة | عدم تسجيل معيار `Dummy` وقاعدة استدلالية في بداية المشروع | إلزام كل مشروع بإثبات تفوق إحصائي ومالي على `DummyClassifier` أولاً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمراجعة عقد `Pydantic v2` ومعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يكشف انهيار `PR-AUC` وصافي القيمة التجارية للنموذج المتسرّب في الإنتاج، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/ml_workflow_framing.py --out /tmp/sdc_t02_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_problem_framing_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Google for Developers — Introduction to Machine Learning Problem Framing](https://developers.google.com/machine-learning/problem-framing) — الدليل المرجعي لتحويل أهداف الأعمال إلى صياغة تعلّم آلة منضبطة وتحديد متى لا نحتاج إلى ML.
- [Google for Developers — Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) — قواعد عملية مجربة لبناء خطوط الأساس ومنع أخطاء الصياغة والتسرب قبل النشر.
- [scikit-learn — DummyClassifier Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) — التوثيق الرسمي لبناء خطوط الأساس القياسية لمقارنة النماذج بنزاهة.
- [scikit-learn User Guide — Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html) — خريطة شاملة لطرق التعلّم الخاضع للإشراف ومتى تختار كل عائلة.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — A Gentle Introduction to Machine Learning](https://www.youtube.com/watch?v=Gv9_4yMHFhI) *(EN — شرح واضح وبصري لصياغة مسائل تعلّم الآلة وبناء خط الأساس والتقييم الصادق)*.
- [freeCodeCamp.org — Machine Learning with Python and Scikit-Learn (Full Course)](https://www.youtube.com/watch?v=hDKCxebp88A) *(EN — مسار عملي متكامل يغطي هيكلة مشاريع تعلّم الآلة وبناء خطوط `scikit-learn` من الصياغة حتى التقييم)*.
- [freeCodeCamp.org — Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg) *(EN — خريطة تأسيسية لسير عمل تعلّم الآلة من تجهيز البيانات إلى اختيار النموذج)*.

---

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة التالية: تقسيم البيانات ومنع تسرّب البيانات](../02-dataset-splits-and-leakage/README.md)
