[⬅️ المحطة السابقة](../01-problem-framing-and-ml-workflow/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-preprocessing-and-feature-engineering/README.md)

---

# المحطة 02 — `Dataset splits and leakage` | تقسيم البيانات ومنع تسرب البيانات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/02-dataset-splits-and-leakage/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — صياغة المشكلة وسير عمل تعلّم الآلة](../01-problem-framing-and-ml-workflow/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/leakage_safe_splitter.py`](examples/leakage_safe_splitter.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

يُعد **تسرب البيانات (`Data Leakage`)** أكثر الأخطاء خداعاً في تعلّم الآلة: يحقق النموذج دقة `95%` في بيئة التطوير، ثم ينهار في الإنتاج فور مواجهة مستخدمين جدد أو أيام مستقبلية.

تركز هذه المحطة على اختيار استراتيجية التقسيم الصحيحة حسب بنية البيانات (`Stratified`، و`Group`، و`Temporal`) وفرض قاعدة ذهبية لا استثناء فيها: **يتم التقسيم أولاً قبل حساب أي متوسط أو انحراف معياري أو ترميز**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التفريق بين التقسيم الطبقي (`Stratified`) وتقسيم المجموعات (`Group Split`) والتقسيم الزمني (`Temporal Split`).
2. اكتشاف تسرب المعالجة المسبقة (`Preprocessing Leakage`) وتسرب الكيانات المتكررة (`Entity Overlap`).
3. كتابة دوال تحقق آلية (`assert_leakage_free`) تضمن صفر تداخل بين `Train / Val / Test`.
4. قياس الفارق الكمي بين التقييم المضلّل بتسرب الكيانات والتقييم الصادق الآمن.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار التقسيم الآمن من التسرب (`Leakage-Free Pipeline`)

```mermaid
flowchart LR
    RAW["البيانات الخام (Raw Dataset)"] --> SPLIT["1. تقسيم أولاً (Stratified / Group / Temporal)"]
    SPLIT --> TR["Train Set"]
    SPLIT --> VA["Val / Test Sets"]
    TR --> FIT["2. fit() للمعالجة على Train فقط"]
    FIT --> TRANS["3. transform() لمجموعتي Train وTest بنفس المعاملات"]
```

### اختيار استراتيجية التقسيم المناسبة

| طبيعة البيانات | الاستراتيجية الصحيحة | الخطر عند استخدام التقسيم العشوائي |
| :--- | :--- | :--- |
| صفوف مستقلة مع اختلال فئات | `Stratified Split` | فقدان الفئة النادرة من مجموعة الاختبار |
| عدة سجلات لنفس المستخدم أو المريض | `Group Split` | حفظ هوية المستخدم بدل تعلّم النمط العام |
| طلبات أو معاملات مرتبة زمنياً | `Temporal Split` | استراق النظر إلى أنماط المستقبل (`Look-ahead`) |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| توحيد القياس (`StandardScaler`) على كامل الجدول قبل `train_test_split` | تتسرب إحصاءات مجموعة الاختبار إلى التدريب فترتفع النتيجة بشكل زائف | استدعاء `fit()` على `Train` فقط ثم `transform()` على `Val/Test` |
| تطبيق التقسيم العشوائي على بيانات تحوي عدة زيارات لنفس العميل | يتوزع العميل الواحد بين التدريب والاختبار وتُقاس القدرة على التذكر لا التعميم | عزل الكيانات عبر `group_split` والتحقق من `train_ids & test_ids == set()` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Cross-validation & Splitting](https://scikit-learn.org/stable/modules/cross_validation.html) — دليل اختيار استراتيجيات التقسيم الطبقية والزمنية والمجمّعة.
- [scikit-learn — Common Pitfalls: Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html) — أمثلة موثقة لأشهر حالات تسرب البيانات وكيفية إغلاقها.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cross Validation Fundamentals](https://www.youtube.com/watch?v=fSytzGwwBVw) *(EN)* — *أساسيات تقسيم البيانات وتجنب تلوث التقييم ببيانات التدريب.*
- [Udacity — K-Fold Cross Validation](https://www.youtube.com/watch?v=TIgfjmp-4BA) *(EN)* — *تطبيق تقسيم K-Fold لفحص ثبات التعميم ومنع التسرب.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يُظهر التطبيق العملي عملياً كيف يحقق التقسيم الطبقي العشوائي على سجلات متكررة للمستخدمين دقة خادعة نتيجة حفظ الكيانات، مقابل التقييم النزيه عبر `group_split` و`temporal_split` وفحص التداخل.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/leakage_safe_splitter.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تقسيم زمني بفاصل أمان (Embargo Gap) والتحقق من التسرب (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تنفيذ `group_split` و`temporal_split` وفحص عدم وجود أي تداخل.
- [ ] التأكد من حساب `mean` و`std` من بيانات التدريب وحدها.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/leakage_safe_splitter.py`](examples/leakage_safe_splitter.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-problem-framing-and-ml-workflow/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-preprocessing-and-feature-engineering/README.md)
