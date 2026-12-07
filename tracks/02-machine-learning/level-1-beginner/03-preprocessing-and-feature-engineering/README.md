[⬅️ المحطة السابقة](../02-dataset-splits-and-leakage/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-regression-and-classification/README.md)

---

# المحطة 03 — `Preprocessing & feature engineering` | المعالجة المسبقة وهندسة الخصائص

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/03-preprocessing-and-feature-engineering/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — تقسيم البيانات ومنع تسرب البيانات](../02-dataset-splits-and-leakage/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/feature_pipeline_transformers.py`](examples/feature_pipeline_transformers.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

لا تدخل البيانات الواقعية إلى النموذج نظيفةً أبداً؛ فهي تحوي قيماً مفقودة، توزيعات مالية شديدة الالتواء، وساعات يومية دائرية، وفئات نصية لم تظهر في التدريب (`Unseen Categories`).

تعلّم هذه المحطة تصميم محوّلات حالة (`Stateful Transformers`) بنمط `fit/transform`: تعويض الوسيط مع مؤشر الغياب، توحيد القياس، ترميز الفئات الآمن، الترميز الهدف المنعّم (`Smoothed Target Encoding`)، وهندسة خصائص المجال (`log1p`، النسب، والترميز الدائري `sin/cos`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء `MedianImputer` مع عمود مؤشر الغياب (`_missing`) لحفظ إشارة القيم المفقودة.
2. تطبيق `StandardScaler` و`OneHotEncoder` مع معالجة القيم غير المرئية (`Unseen`) دون انهيار.
3. تنفيذ `SmoothedTargetEncoder` داخل بيانات التدريب فقط لتفادي فرط التخصيص على الفئات النادرة.
4. ابتكار خصائص مجال ذات معنى: `log1p` للتوزيعات الملتوية، النسب (`ratio`)، والتمثيل الدائري (`sin/cos`) للزمن.

---

## 3. الشرح المفاهيمي والتقني المركز

### سلسلة التحويلات الآمنة للبيانات الجدولية

```mermaid
flowchart LR
    IN["بيانات خام (رقمية + فئوية + زمنية)"] --> IMP["MedianImputer + Missing Flag"]
    IMP --> ENG["هندسة الخصائص (log1p + Ratio + sin/cos)"]
    ENG --> SCALE["StandardScaler (Train Stats Only)"]
    IN --> CAT["OneHot / Smoothed Target Encoder"]
    SCALE --> VEC["مصفوفة خصائص جاهزة للنموذج"]
    CAT --> VEC
```

### مقارنة طرق المعالجة والترميز

| المحوّل | متى نستخدمه؟ | احتياط حرج في الإنتاج |
| :--- | :--- | :--- |
| `MedianImputer + Flag` | وجود قيم مفقودة مع احتمالية كون الغياب نفسه دلالة | حساب الوسيط من `Train` فقط وإضافة مؤشر `0/1` |
| `OneHotEncoder` | فئات محدودة العدد (`<= 15`) للنماذج الخطية | تجاهل أي فئة جديدة في الاختبار بأصفار دون خطأ |
| `SmoothedTargetEncoder` | فئات كثيرة (`مدن / متاجر`) | التنعيم نحو المتوسط العام عبر `smoothing` وحسابه داخل `Train` فقط |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترك الساعة `23` و`00` كأرقام خطية خام | يظن النموذج أن الساعة `23` بعيدة جداً عن `0` رغم تجاورهما الفعلي | تحويل الزمن إلى إحداثيين دائريين `sin(2πh/24)` و`cos(2πh/24)` |
| تطبيق `Target Encoding` بدون تنعيم على فئة ظهرت مرتين فقط | تأخذ الفئة النادرة احتمال `1.0` أو `0.0` وتسبب `Overfitting` حاداً | إضافة معامل تنعيم بايزي (`m-estimate`) يسحب النادرة نحو المتوسط العام |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Preprocessing Data](https://scikit-learn.org/stable/modules/preprocessing.html) — المرجع القياسي للتحويلات العددية والفئوية وتعويض القيم المفقودة.
- [Google ML Crash Course — Numerical & Categorical Data](https://developers.google.com/machine-learning/crash-course/numerical-data) — مبادئ التطبيع والتحويل اللوغاريتمي وتمثيل الفئات.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN)* — *تنظيف القيم المفقودة وتجهيز الأعمدة الرقمية والفئوية.*
- [Hesham Asem — ما هو علم تعلّم الآلة](https://www.youtube.com/watch?v=9-UTJxHXlVQ) *(عربي)* — *مقدمة عربية لفهم الخصائص وتمثيل البيانات للخوارزميات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال جميع المحوّلات (`MedianImputer`، و`StandardScaler`، و`OneHotEncoder`، و`SmoothedTargetEncoder`) في بايثون القياسية مع اختبار مدينة غير مرئية (`Abha`) وقيم مفقودة في الاختبار.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/feature_pipeline_transformers.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة محوّل RobustScaler وتجربة حساسية القيم الشاذة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة متى يُفضّل `RobustScaler` على `StandardScaler` عند وجود قيم شاذة.
- [ ] حماية خطوط المعالجة من الفئات الجديدة والقيم الفارغة في الاختبار.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/feature_pipeline_transformers.py`](examples/feature_pipeline_transformers.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-dataset-splits-and-leakage/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-regression-and-classification/README.md)
