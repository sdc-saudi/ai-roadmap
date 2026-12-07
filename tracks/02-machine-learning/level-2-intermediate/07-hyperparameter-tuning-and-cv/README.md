[⬅️ المحطة السابقة](../06-tree-ensembles-and-boosting/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-unsupervised-learning/README.md)

---

# المحطة 07 — `Hyperparameter tuning and CV` | ضبط المعاملات الفائقة والتحقق المتقاطع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/07-hyperparameter-tuning-and-cv/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — نماذج الأشجار والتعزيز (Boosting)](../06-tree-ensembles-and-boosting/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cv_and_tuning.py`](examples/cv_and_tuning.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تقسيم البيانات إلى `Train/Test` مرة واحدة فقط يجعل التقييم رهينةً لحضِّ تلك العينة، بينما استخدام نفس مجموعة التحقق لعشرات التجارب في ضبط المعاملات (`Hyperparameter Tuning`) يسرّب قرارات الاختيار إلى التقييم!

تشرح هذه المحطة **التحقق المتقاطع الطبقي (`Stratified K-Fold CV`)**، ومقارنة البحث الشبكي (`Grid Search`) بالبحث العشوائي (`Random Search`)، وأهمية **التحقق المتداخل (`Nested CV`)** للحصول على تقدير نزيه خالٍ من تحيز الاختيار.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تقسيم البيانات إلى طيّات متساوية النسب (`Stratified K-Fold`) مع عزل التقييس داخل كل طيّة.
2. تنفيذ البحث الشبكي (`Grid Search`) ومقارنة المتوسط والانحراف المعياري عبر الطيّات (`mean ± std`).
3. تطبيق التحقق المتداخل (`Nested CV`) لفصل حلقة اختيار المعاملات عن حلقة تقدير الأداء النهائي.
4. إدراك متى يتفوق البحث العشوائي على البحث الشبكي في المساحات عالية الأبعاد.

---

## 3. الشرح المفاهيمي والتقني المركز

### التحقق المتداخل (`Nested CV`) لمنع تحيز اختيار المعاملات

```mermaid
flowchart TD
    ALL["البيانات الكاملة"] --> OUT["Outer K-Fold (اختبار نهائي نزيه)"]
    OUT --> DEV["Outer Train Folds"]
    OUT --> TE["Outer Test Fold (محجوز كلياً)"]
    DEV --> INN["Inner K-Fold Grid/Random Search"]
    INN --> BEST["أفضل معاملات للإطار الداخلي"]
    BEST --> EVAL["تدريب على DEV واختبار مرة واحدة على TE"]
```

### مقارنة طرق البحث عن المعاملات الفائقة

| الطريقة | الكفاءة في المساحات الكبيرة | الميزة الأساسية | الاستخدام الأمثل |
| :--- | :--- | :--- | :--- |
| `Grid Search` | تنفجر أسياً مع عدد المعاملات | تغطية شاملة لكل التركيبات | `2-3` معاملات بنطاق ضيق |
| `Random Search` | أعلى كفاءة لنفس الميزانية | يستكشف قيماً متنوعة للمعاملات المؤثرة | `4+` معاملات متصلة ولوغاريتمية |
| `Nested CV` | كلفة حسابية أعلى (`Outer × Inner`) | يزيل التفاؤل المزيّف من التقييم | مقارنة موثوقة بين عائلات النماذج |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| توحيد قياس البيانات (`StandardScaler`) قبل حلقة `K-Fold` | يُعد هذا تسرباً صامتاً من طيّات التحقق إلى التدريب | إجراء `fit` للتقييس داخل كل طيّة تدريب على حدة فقط |
| اعتبار أعلى نتيجة في البحث الشبكي هي أداء الإنتاج المتوقع | اختيار الأفضل من بين عشرات التجارب يلتقط جزءاً من الحظ العشوائي (`Selection Bias`) | استخدام `Nested CV` أو الاحتفاظ بمجموعة `Test` منفصلة تماماً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Tuning the Hyper-parameters of an Estimator](https://scikit-learn.org/stable/modules/grid_search.html) — دليل البحث الشبكي والعشوائي واستخدام مقاييس التقييم المتعددة.
- [scikit-learn — Nested versus Non-Nested Cross-Validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) — إثبات عملي لفرق التفاؤل بين التحقق العادي والمتداخل.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cross Validation Fundamentals](https://www.youtube.com/watch?v=fSytzGwwBVw) *(EN)* — *ضبط المعاملات باستخدام التحقق المتقاطع دون تسرّب.*
- [StatQuest — XGBoost in Python from Start to Finish](https://www.youtube.com/watch?v=GrJP9FLV3FE) *(EN)* — *ضبط شجرة المعاملات في نماذج XGBoost عملياً.*
- [StatQuest — Bias and Variance Tradeoff](https://www.youtube.com/watch?v=EuBBz3bI-aA) *(EN)* — *توازن التحيز والتباين أثناء البحث عن أفضل المعاملات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدير السكربت بحثاً شبكياً عبر `4-Fold Stratified CV` مع توحيد القياس معزول داخل كل طيّة، ثم يقارن النتيجة بأداء `Nested CV` النزيه.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/cv_and_tuning.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة Random Search ومقارنة ميزانيته بالبحث الشبكي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] عزل خطوات المعالجة المسبقة داخل كل طيّة من طيّات `CV`.
- [ ] قراءة `mean ± std` عبر الطيّات وليس فقط أعلى رقم منفرد.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/cv_and_tuning.py`](examples/cv_and_tuning.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-tree-ensembles-and-boosting/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-unsupervised-learning/README.md)
