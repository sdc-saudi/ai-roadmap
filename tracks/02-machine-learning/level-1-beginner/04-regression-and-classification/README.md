[⬅️ المحطة السابقة](../03-preprocessing-and-feature-engineering/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-metrics-and-baselines/README.md)

---

# المحطة 04 — `Regression and classification` | الانحدار والتصنيف

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/04-regression-and-classification/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/linear_and_logistic_gd.py`](examples/linear_and_logistic_gd.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

يشكّل الانحدار الخطي (`Linear Regression`) والانحدار اللوجستي (`Logistic Regression`) العمود الفقري للنماذج المفسّرة والسريعة؛ وفهم آلية تحسينهما عبر **النزول التدريجي (`Gradient Descent`)** وتنظيم الأوزان (`L2 Regularization`) يفتح الباب لفهم كل نماذج التعلّم الحديثة.

تستعرض هذه المحطة بناء النموذجين من الصفر، ومراقبة انخفاض دالة الخسارة (`MSE` و`Binary Cross-Entropy`)، وفهم أثر معدل التعلّم (`Learning Rate`) وتوحيد مقياس الخصائص على سرعة التقارب.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء نموذج `LinearRegressionGD` مع تنظيم `L2 (Ridge)` لحساب التوقعات المستمرة.
2. بناء نموذج `LogisticRegressionGD` بدالة `Sigmoid` وخسارة `Binary Cross-Entropy` للتصنيف الثنائي.
3. تتبّع منحنى الخسارة (`loss_history`) للتحقق من التقارب وتفادي انفجار التدرج.
4. فهم سبب ضرورة توحيد قياس الخصائص قبل تشغيل خوارزميات النزول التدريجي.

---

## 3. الشرح المفاهيمي والتقني المركز

### حلقة التدريب بالنزول التدريجي (`Gradient Descent Loop`)

```mermaid
flowchart LR
    X["خصائص موحدة القياس (Standardized X)"] --> FWD["التمرير الأمامي (w·x + b)"]
    FWD --> LOSS["حساب الخسارة (MSE أو BCE + L2)"]
    LOSS --> GRAD["حساب التدرج (Gradients)"]
    GRAD --> UPD["تحديث الأوزان (w -= lr * grad)"]
    UPD --> FWD
```

### مقارنة الانحدار الخطي مقابل اللوجستي

| الخاصية | الانحدار الخطي (`Linear / Ridge`) | الانحدار اللوجستي (`Logistic`) |
| :--- | :--- | :--- |
| **المخرج المطلوب** | قيمة عددية مستمرة (`السعر / التكلفة`) | احتمال انتماء للفئة `[0, 1]` عبر `Sigmoid` |
| **دالة الخسارة** | متوسط مربع الخطأ (`MSE`) | الإنتروبيا المتقاطعة الثنائية (`BCE`) |
| **دور `L2 Penalty`** | تقليص الأوزان الكبيرة لمنع فرط التخصيص | تثبيت الحدود ومنع تضخم الأوزان عند القابلية للفصل |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل النزول التدريجي بدون توحيد قياس الخصائص | تذبذب الخسارة أو فشل التقارب لأن ميزة بنطاق `[0..10000]` تطغى على ميزة `[0..1]` | تطبيق `StandardScaler` من التدريب قبل حلقة التدريب |
| اختيار `lr` كبير جداً دون مراقبة الخسارة | تتضاعف الخسارة (`Overflow`) بدلاً من التناقص | مراقبة `loss_history` وخفض `lr` أو تفعيل تدرج متناقص |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Google ML Crash Course — Linear & Logistic Regression](https://developers.google.com/machine-learning/crash-course/linear-regression) — شرح تفاعلي للانحدار الخطي واللوجستي والنزول التدريجي.
- [scikit-learn — Linear Models](https://scikit-learn.org/stable/modules/linear_model.html) — توثيق نماذج Ridge وLogisticRegression وخيارات التنظيم.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Linear Regression, Clearly Explained](https://www.youtube.com/watch?v=7ArmBVF2dCs) *(EN)* — *شرح بصري دقيق لخوارزمية الانحدار الخطي.*
- [StatQuest — Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) *(EN)* — *فهم الانحدار اللوجستي للتصنيف الثنائي واحتمالات التنبؤ.*
- [freeCodeCamp.org — Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg) *(EN)* — *تطبيق عملي لنماذج التصنيف والانحدار بلغة Python.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدرّب السكربت نموذجي `LinearRegressionGD` و`LogisticRegressionGD` ببايثون القياسية على بيانات تسعير حوسبة سحابية وتوقع تسرب اشتراكات، مع التحقق من تناقص الخسارة ودقة الاختبار.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/linear_and_logistic_gd.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة L1 Lasso-style Shrinkage وتجربة حساسية معدل التعلّم (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة الرياضية بين التوقع والخطأ وتحديث الأوزان في `GD`.
- [ ] التمييز بين دالة الخسارة `MSE` للانحدار و`BCE` للتصنيف.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/linear_and_logistic_gd.py`](examples/linear_and_logistic_gd.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-preprocessing-and-feature-engineering/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-metrics-and-baselines/README.md)
