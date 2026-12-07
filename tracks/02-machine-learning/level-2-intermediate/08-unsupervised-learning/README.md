[⬅️ المحطة السابقة](../07-hyperparameter-tuning-and-cv/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-imbalanced-data-and-calibration/README.md)

---

# المحطة 08 — `Unsupervised learning` | التعلّم غير الخاضع للإشراف

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/08-unsupervised-learning/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/kmeans_pca_clustering.py`](examples/kmeans_pca_clustering.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تتوفر البيانات في الكثير من المهام الواقعية — مثل تقسيم شرائح العملاء أو تجميع سلوك الأجهزة — بدون أي تصنيفات مسبقة (`Unlabeled Data`). هنا يعمل **التعلّم غير الخاضع للإشراف (`Unsupervised Learning`)** على اكتشاف البنية الكامنة وتلخيص الأبعاد.

تركز هذه المحطة على خوارزمية التجميع **`K-Means++`**، وتقييم جودة العناقيد بمقياس **`Silhouette Score`**، وضغط الأبعاد عبر **تحليل المكونات الرئيسية (`PCA`)** مع قياس نسبة التباين المفسَّر.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق تهيئة **`K-Means++`** لتفادي وقوع المراكز الابتدائية في حلول محلية رديئة.
2. تقييم عدد العناقيد الأمثل `K` بموازنة القصور الذاتي (`Inertia / Elbow`) مع **`Silhouette Score`**.
3. بناء إسقاط **`PCA`** ثنائي الأبعاد عبر مصفوفة التغاير وحساب التباين المفسَّر (`Explained Variance`).
4. تجنّب تشغيل التجميع القائم على المسافة قبل توحيد مقياس الخصائص.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط أنابيب التجميع وضغط الأبعاد

```mermaid
flowchart LR
    RAW["بيانات غير مصنفة"] --> SC["توحيد القياس (StandardScaler)"]
    SC --> KM["K-Means++ (تدوير K = 2..5)"]
    KM --> EVAL["اختيار K الأعلى في Silhouette Score"]
    SC --> PCA["PCA 2D (أعلى مركبتين للتباين)"]
    EVAL --> SEG["تسمية الشرائح وفحصها بصرياً عبر PCA"]
    PCA --> SEG
```

### تفسير مؤشرات التقييم غير الخاضعة للإشراف

| المؤشر | المدى / السلوك | كيف يُقرأ عملياً؟ |
| :--- | :--- | :--- |
| `Inertia (WCSS)` | يتناقص دائماً كلما زاد `K` | يبحث عن نقطة الانكسار (`Elbow`) حيث يتباطأ التحسن |
| `Silhouette Score` | من `-1` إلى `+1` | فوق `0.50` يدل على انفصال واضح؛ قرب الصفر يعني تداخلاً |
| `Explained Variance Ratio` | نسبة من `0%` إلى `100%` | يقيس كم من معلومات الأبعاد الأصلية احتفظ بها `PCA` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل `K-Means` على الدخل بالريال (`0..50000`) والعمر (`18..65`) بدون توحيد قياس | تسيطر ميزة الدخل كلياً على المسافة الإقليدية ويصبح العمر مهملاً | تطبيق `StandardScaler` قبل حساب أي مسافات أو `PCA` |
| اختيار `K` بناءً على أقل `Inertia` فقط | أقل `Inertia` تكون دائماً عند `K = N` (كل نقطة عنقود مستقل!) | الاعتماد على `Silhouette Score` وقابلية تفسير الشرائح للأعمال |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Clustering](https://scikit-learn.org/stable/modules/clustering.html) — مقارنة خوارزميات التجميع ومؤشرات تقييمها مثل Silhouette.
- [scikit-learn — Principal Component Analysis (PCA)](https://scikit-learn.org/stable/modules/decomposition.html#pca) — شرح استخراج المكونات الرئيسية ونسبة التباين المفسر.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — K-means Clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) *(EN)* — *خوارزمية K-means لتجميع البيانات غير المصنّفة.*
- [StatQuest — Principal Component Analysis (PCA)](https://www.youtube.com/watch?v=FgakZw6K1QQ) *(EN)* — *تقليل الأبعاد عبر تحليل المكونات الرئيسية خطوة بخطوة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال خوارزمية `K-Means++` ومؤشر `Silhouette` عبر قيم `K=2..5` ثم يحسب إسقاط `PCA` ثنائي الأبعاد ونسبة التباين المفسّر ببايثون القياسية الخالصة.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/kmeans_pca_clustering.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تلخيص ملفات المراكز (Cluster Profiles) وفحص أثر البذرة العشوائية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة لماذا تتفوق تهيئة `K-Means++` على التهيئة العشوائية الساذجة.
- [ ] قراءة `Silhouette Score` و`Explained Variance Ratio` بشكل سليم.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/kmeans_pca_clustering.py`](examples/kmeans_pca_clustering.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-hyperparameter-tuning-and-cv/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-imbalanced-data-and-calibration/README.md)
