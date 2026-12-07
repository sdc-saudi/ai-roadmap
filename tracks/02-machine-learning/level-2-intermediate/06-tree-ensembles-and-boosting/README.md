[⬅️ المحطة السابقة](../../level-1-beginner/05-metrics-and-baselines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-hyperparameter-tuning-and-cv/README.md)

---

# المحطة 06 — `Tree ensembles and boosting` | نماذج الأشجار والتعزيز (Boosting)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/06-tree-ensembles-and-boosting/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 05 — مقاييس التقييم وخطوط الأساس](../../level-1-beginner/05-metrics-and-baselines/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tree_ensembles_boosting.py`](examples/tree_ensembles_boosting.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تفوق البيانات الجدولية المعقدة قدرة الحدود الخطية البسيطة؛ إذ تتداخل فيها الشروط غير الخطية والتفاعلات بين الخصائص. هنا تتألق مجمّعات أشجار القرار بطريقتين متكاملتين:

- **التجميع (`Bagging / Random Forest`):** تدريب عشرات الأشجار المستقلة على عينات Bootstrap لخفض التباين (`Variance`).
- **التعزيز التدرجي (`Gradient Boosting`):** بناء أشجار ضحلة متتابعة تتعلّم كل شجرة من أخطاء ما قبلها لخفض التحيز (`Bias`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم بناء شجرة القرار (`RegressionTree`) باختيار نقطة القطع المثلى لتقليل خطأ التربيع (`SSE`).
2. بناء غابة عشوائية (`RandomForestClassifier`) تعتمد على التمهيد العشوائي وانتقاء مجموعة فرعية من الخصائص (`max_features`).
3. تنفيذ التعزيز التدرجي (`GradientBoostingClassifier`) عبر تحديث احتمالات `Log-Odds` خطوة بخطوة بمعدل التعلّم (`Learning Rate`).
4. مقارنة شجرة واحدة ضحلة أمام الغابة العشوائية والتعزيز التدرجي على بيانات غير خطية.

---

## 3. الشرح المفاهيمي والتقني المركز

### الفرق الجوهري بين Bagging وBoosting

```mermaid
flowchart LR
    DATA["بيانات التدريب"] --> RF["Random Forest (أشجار متوازية عميقة)"]
    RF --> AVG["متوسط التوقعات -> خفض Variance"]
    DATA --> GB1["Tree 1 (تتعلّم النمط العام)"]
    GB1 --> RES1["حساب البواقي (y - p)"]
    RES1 --> GB2["Tree 2 (تصحّح أخطاء Tree 1)"]
    GB2 --> SUM["مجموع مرجّح بمعامل التعلم (lr) -> خفض Bias"]
```

### مقارنة المعاملات والسلوك

| النموذج | آلية العمل | أهم معاملات الضبط | الخطر الرئيسي |
| :--- | :--- | :--- | :--- |
| `Single Tree` | تقسيم هرمي واحد | `max_depth`، و`min_samples_split` | حساسية عالية لتغير البيانات (`High Variance`) |
| `Random Forest` | أشجار متوازية مستقلة | `n_estimators`، و`max_features`، و`max_depth` | بطء الاستدلال مع المئات من الأشجار العميقة |
| `Gradient Boosting` | أشجار متتابعة على البواقي | `n_estimators`، و`lr`، و`max_depth (2-4)` | فرط التخصيص إذا زادت الأشجار دون تقليص `lr` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترك شجرة القرار تنمو بلا حد (`max_depth=None`) | تحفظ الشجرة كل ضوضاء التدريب وتفشل على الاختبار | تقييد `max_depth` و`min_samples_split` واستخدام التجميع أو التعزيز |
| رفع `lr` في Gradient Boosting إلى `1.0` مع عدد أشجار كبير | تتجاوز التحديثات نقطة التوازن وتبدأ بملاحقة الضوضاء | استخدام `lr` صغير (`0.05 - 0.25`) مع مراقبة التحقق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html) — التوثيق الرسمي لطرق Bagging وRandom Forest وGradient Boosting.
- [XGBoost Documentation — Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) — الشرح الرياضي الواضح لأشجار التعزيز التدرجي ودالة الهدف.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Decision and Classification Trees](https://www.youtube.com/watch?v=_L39rN6gz7Y) *(EN)* — *كيف تُبنى أشجار القرار ومعايير الانقسام.*
- [StatQuest — Random Forests Part 1](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) *(EN)* — *مفهوم الغابات العشوائية وخفض التباين بالتجميع.*
- [StatQuest — Gradient Boost Part 1](https://www.youtube.com/watch?v=3CC4N4z3GJc) *(EN)* — *آلية التعزيز المتدرج لتحسين الأخطاء المتبقية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال ثلاثة نماذج كاملة من الصفر ببايثون القياسية (`RegressionTree`، و`RandomForestClassifier`، و`GradientBoostingClassifier`) على مسألة تصنيف غير خطية لإبراز التفوق الكاسح للمجمّعات على الشجرة المفردة.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/tree_ensembles_boosting.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار أثر العمق ومعدل التعلم (Shrinkage) في التعزيز التدرجي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم كيف يخفض `Random Forest` التباين وكيف يخفض `Gradient Boosting` التحيز.
- [ ] الربط العملي بين `lr` و`n_estimators` في التعزيز التدرجي.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/tree_ensembles_boosting.py`](examples/tree_ensembles_boosting.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-metrics-and-baselines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-hyperparameter-tuning-and-cv/README.md)
