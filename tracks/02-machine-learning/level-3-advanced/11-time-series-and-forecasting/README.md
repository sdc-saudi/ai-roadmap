[⬅️ المحطة السابقة](../../level-2-intermediate/10-explainability-and-error-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-recommender-systems/README.md)

---

# المحطة 11 — `Time series and forecasting` | السلاسل الزمنية والتنبؤ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/11-time-series-and-forecasting/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 10 — قابلية التفسير وتحليل الأخطاء](../../level-2-intermediate/10-explainability-and-error-analysis/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/timeseries_forecasting.py`](examples/timeseries_forecasting.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

السلاسل الزمنية لا تتبع فرضية الاستقلالية العشوائية؛ فقيمة اليوم مرتبطة بالأمس وبنفس اليوم من الأسبوع الماضي (`Seasonality`) وبالاتجاه العام (`Trend`). لذلك يؤدي استخدام `K-Fold` العشوائي إلى تسرب المستقبل مباشرة نحو التدريب!

تقدم هذه المحطة أساليب التقييم الزمني الصحيحة عبر **الأصل المتدحرج (`Rolling-Origin CV`)**، ومقارنة خط الأساس الموسمي (`Seasonal Naive`) مع نموذج **`Holt-Winters`** ونموذج انحدار التأخيرات الزمنية (`Lag-Ridge`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق التحقق المتوسع عبر الزمن (**`Rolling-Origin / Expanding-Window CV`**) دون أي تسرب مستقبلي.
2. بناء خط الأساس الموسمي (`Seasonal Naive`) وحساب مقياس **`MASE`** المعياري.
3. تنفيذ التنعيم الأسي الثلاثي (**`Additive Holt-Winters`**) لالتقاط المستوى والاتجاه والموسمية.
4. تصميم ميزات التأخير الزمني (`lag_1, lag_2, lag_7`) والتنبؤ التكراري متعدد الخطوات (`Recursive Multi-Step`).

---

## 3. الشرح المفاهيمي والتقني المركز

### التحقق الزمني بالأصل المتدحرج (`Rolling-Origin Evaluation`)

```mermaid
flowchart LR
    S1["Split 1: Train [1..56] -> Forecast [57..63]"] --> S2["Split 2: Train [1..63] -> Forecast [64..70]"]
    S2 --> S3["Split 3: Train [1..70] -> Forecast [71..77]"]
    S3 --> MET["متوسط MAE و MASE عبر كل النوافذ"]
```

### مقارنة نماذج السلاسل الزمنية

| النموذج | آلية التنبؤ | متى يلمع؟ |
| :--- | :--- | :--- |
| `Seasonal Naive` | يعيد قيمة نفس اليوم من الأسبوع/الموسم السابق | خط أساس إلزامي سريع؛ إذا لم يتفوق نموذجك عليه فالمشكلة في النمذجة! |
| `Holt-Winters` | يحدّث المستوى والاتجاه والموسمية أُسياً | سلاسل أحادية البعد ذات موسمية واضحة واتجاه متغير |
| `Lag-Ridge ML` | يتعلم أوزان التأخيرات السببية (`t-1, t-7`) | عند توفر خصائص إضافية كالعطل والطقس والأسعار |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام `Shuffle=True` أو متوسطات متحركة مركزية (`Centered Rolling`) على السلسلة | تسرب قراءات الغد داخل ميزات اليوم | استخدام تأخيرات ماضية حصراً (`t - 1`، و`t - 7`) ونوافذ متزايدة زمنياً |
| إغفال قياس `MASE` أو `Seasonal Naive` | قد يبدو الخطأ صغيراً رقمياً لكنه أسوأ من نسخ أرقام الأسبوع الماضي! | اشتراط `MASE < 1.0` كحد أدنى لقبول أي نموذج تنبؤ |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Hyndman & Athanasopoulos — Forecasting: Principles and Practice](https://otexts.com/fpp3/) — المرجع الأكاديمي والعملي الأشهر لتحليل السلاسل الزمنية وHolt-Winters وMASE.
- [scikit-learn — TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — طريقة التقسيم الزمني المدمجة دون تداخل مستقبلي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Time Series Forecasting in Python](https://www.youtube.com/watch?v=fxx_E0ojKrc) *(EN)* — *الأسس التطبيقية للتنبؤ بالسلاسل الزمنية والتقييم الزمني.*
- [StatQuest — The Essence of Linear Regression](https://www.youtube.com/watch?v=aFDOzpTeg0s) *(EN)* — *نمذجة الاتجاهات والانحدار في البيانات المتسلسلة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن السكربت `SeasonalNaive` و`HoltWinters` و`LagRidge` عبر نوافذ زمنية متدحرجة على طلب يومي أسبوعي، ويتحقق من تحقيق `MASE < 1.0`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/timeseries_forecasting.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة ميزة المتوسط المتحرك الماضي (Rolling Mean) وحساب RMSE عبر النوافذ (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب فشل التقسيم العشوائي في السلاسل الزمنية.
- [ ] تفسير قيمة `MASE` مقارنة بخط الأساس الموسمي.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/timeseries_forecasting.py`](examples/timeseries_forecasting.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-explainability-and-error-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-recommender-systems/README.md)
