[⬅️ المحطة السابقة](../06-experiment-tracking/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-cicd-for-ml/README.md)

---

# المحطة 07 — `Data and model versioning` | إدارة إصدارات البيانات والنماذج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/07-data-and-model-versioning/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — تتبع التجارب البرمجية](../06-experiment-tracking/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/content_version_store.py`](examples/content_version_store.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

يحفظ `Git` ملفات الكود النصية بكفاءة، لكنه ينهار سريعاً إذا أُضيفت إليه ملفات بيانات ضخمة أو أوزان نماذج ثنائية؛ كما أن استبدال ملف `train.csv` بنفس الاسم يدمّر إمكانية معرفة البيانات التي دُرّب عليها نموذج الإنتاج قبل شهرين.  
تحلّ أنظمة الإصدار العنوني بالمحتوى (**Content-Addressed Versioning** مثل **DVC**) هذه المشكلة بتخزين بصمة `SHA-256` للبيانات والأوزان في مخزن كائنات غير قابل للتعديل، وربط كل إصدار نموذج بسلسلة نسب كاملة (**Lineage**: البيانات + الكود + الإعدادات) في ملف بيان خفيف يُحفظ داخل `Git`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مخزن كائنات معنون بالمحتوى (`Content-Addressed Object Store`) يعتمد على بصمة `SHA-256` لإزالة التكرار وضمان النزاهة.
2. إنشاء وسوم إصدار غير قابلة للتعديل (`Immutable Version Tags`: مثل `v1.0.0`) تمنع الكتابة فوق الإصدارات المنشورة.
3. توثيق سلسلة النسب الكاملة (`Model Lineage`) التي تربط إصدار النموذج ببصمة البيانات ومعرّف الكود والإعدادات.
4. مقارنة إصدارين (`Manifest Diff`) لاكتشاف الملفات المضافة والمعدلة والمحذوفة وتغيّر أعمدة المخطط (`Schema Drift`).

---

## 3. الشرح المفاهيمي والتقني المركز

### التخزين المعنون بالمحتوى وسلسلة النسب (Content-Addressed Store & Lineage)

```mermaid
flowchart LR
    DATA["Dataset Shards<br/>train.csv + eval.csv"] -->|"SHA-256"| OBJ["Immutable Object Store<br/>hash -> bytes"]
    CODE["Git Commit + Config"] --> MAN["Version Manifest (v1.1.0)"]
    OBJ --> MAN
    MAN --> MOD["Model Artifact + Lineage Graph"]
    MAN -.->|"Diff vs v1.0.0"| DIFF["Added / Modified / Removed"]
```

### مقارنة Git التقليدي مقابل إدارة الإصدارات بنمط DVC

| الأداة / المفهوم | ما الذي تحفظه في Git؟ | ما الذي تحفظه في Object Store؟ |
| :--- | :--- | :--- |
| **`Git` وحده** | الكود + الإعدادات + نصوص التوثيق | لا يناسب البيانات الضخمة أو ملفات الأوزان |
| **`Content Store (DVC-style)`** | ملف البيان (`Manifest`) ببصمات `SHA-256` وسلسلة النسب | مقاطع البيانات وملفات الأوزان معنونة بالبصمة دون تكرار |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تعديل وسم إصدار سابق مثل `v1.0.0` أو استبدال بيانات التدريب في نفس المسار | تعطل القدرة على إعادة تدريب النسخة السابقة أو تدقيق نتائجها | جعل الوسوم غير قابلة للتعديل (`Immutable`) وربط كل تعديل بوسم جديد |
| فصل ملف النموذج عن بياناته وكود التدريب | نموذج بلا مرجعية عند حدوث خطأ أو تحقيق تنظيمي | تسجيل ثلاثي النسب دائماً: `(dataset_manifest_hash, git_commit, config_hash)` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، تتبع التجارب، الاختبارات، وأتمتة نشر النماذج.

### ب) مصادر إضافية مختارة
- [DVC Documentation — Versioning Data and Models](https://dvc.org/doc/use-cases/versioning-data-and-models) — الدليل العملي لإدارة إصدارات مجموعات البيانات والنماذج مع Git.
- [Python Docs — `hashlib` Secure Hashes](https://docs.python.org/3/library/hashlib.html) — التوثيق الرسمي لحساب بصمات التشفير `SHA-256` في بايثون.


### ج) شروحات فيديو مختارة (YouTube)
- [Elzero Web School — شرح Git وGitHub للمبتدئين](https://www.youtube.com/watch?v=ACOiGZoqC8w) *(عربي)* — *منهجية تتبع التعديلات وإدارة الإصدارات في المشاريع.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *إدارة إصدارات مجموعات البيانات وملفات الأوزان الكبيرة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفذ التطبيق مخزناً عنونياً بالمحتوى بنمط DVC: يخزن مقاطع البيانات وأوزان النموذج ببصمة `SHA-256` (دون تكرار للمحتوى المتطابق)، ينشئ وسمي `v1.0.0` و`v1.1.0` مع منع استبدال وسم قائم، يتحقق من سلسلة النسب، ويحسب الفارق التفصيلي (`Diff`) بين الإصدارين.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/content_version_store.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التحقق من سلامة النسب وكشف المراجع المفقودة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم التخزين المعنون بالمحتوى وكيف يمنع تكرار البيانات غير المتغيرة.
- [ ] حماية الوسوم المنشورة من الكتابة فوقها وتوثيق سلسلة النسب الكاملة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/content_version_store.py`](examples/content_version_store.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-experiment-tracking/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-cicd-for-ml/README.md)
