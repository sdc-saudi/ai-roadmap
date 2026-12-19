[⬅️ المحطة السابقة](../../level-1-beginner/05-testing-and-reproducibility/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-data-and-model-versioning/README.md)

---

# المحطة 06 — `Experiment tracking` | تتبع التجارب البرمجية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/06-experiment-tracking/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 05 — الاختبارات وقابلية التكرار](../../level-1-beginner/05-testing-and-reproducibility/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/experiment_tracker.py`](examples/experiment_tracker.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تجريب عشرات النماذج والمعاملات الفائقة (`Hyperparameters`) وتسجيل النتائج في ملفات نصية أو جداول يدوية يؤدي سريعاً إلى فقدان أفضل تجربة وعجز الفريق عن تبرير اختيار النموذج النهائي.  
يوفّر **متتبع التجارب (`Experiment Tracker` بنمط MLflow)** سجلاً موحداً ومبنياً على قاعدة بيانات لحفظ المعاملات (`Params`) والمقاييس (`Metrics`) والمخرجات (`Artifacts`) لكل تشغيل (`Run`)، مما يتيح مقارنة التجارب موضوعياً واختيار أفضل مرشح بناءً على الدقة وزمن الاستجابة معاً.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم مخطط قاعدة بيانات علائقية (`SQLite`) يربط بين التجارب (`experiments`) والتشغيلات (`runs`) والمعاملات والمقاييس والمخرجات.
2. تسجيل كل تجربة آلياً مع بصمة `SHA-256` للمخرج وحالة التنفيذ ووقت التشغيل.
3. الاستعلام برمجياً عن أفضل تشغيل (`Best Run`) وفق أي مقياس مستهدف (تعظيم `f1_score` أو تقليل `latency_ms`).
4. توليد جدول مقارنة واضح يبرز الفارق (`Delta`) بين كل تجربة والتجربة المتصدرة.

---

## 3. الشرح المفاهيمي والتقني المركز

### بنية متتبع التجارب القياسي (MLflow-Style Tracking Schema)

```mermaid
flowchart LR
    EXP["Experiment<br/>(churn-prediction-v2)"] --> RUN["Run ID + Status + Git SHA"]
    RUN --> PAR["Params<br/>lr, max_depth, seed"]
    RUN --> MET["Metrics<br/>f1_score, p95_latency_ms"]
    RUN --> ART["Artifacts<br/>model.json + SHA-256"]
```

### مكونات سجل التجربة ومهامها

| الجدول / المكوّن | ماذا يخزن؟ | لماذا لا يكفي تخزين الدقة وحدها؟ |
| :--- | :--- | :--- |
| **`params`** | المعاملات الفائقة، نوع النموذج، البذرة (`seed`) | لإعادة تشغيل التجربة بالضبط عند الحاجة |
| **`metrics`** | مقاييس الجودة (`f1`) ومقاييس التشغيل (`latency_ms`) | نموذج أعلى دقةً بنسبة `0.5%` قد يكون أبطأ `5×` وغير صالح للإنتاج |
| **`artifacts`** | مسار النموذج وحجمه وبصمة `SHA-256` | يربط الأرقام المسجلة بالملف الفعلي الذي سيُنشر |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاعتماد على ذاكرة المطور أو تسمية المجلدات باسم `final_v3_best` | استحالة معرفة أي معاملات وبيانات أنتجت النموذج المنشور | تسجيل كل تشغيل برمجياً داخل `ExperimentTracker` مع ربط `git_sha` |
| المقارنة بناءً على مقياس دقة واحد مع إهمال زمن الاستدلال | فشل النموذج في الإنتاج عند تخطي ميزانية الكمون (`Latency SLA`) | تسجيل `f1_score` و`p95_latency_ms` معاً في كل تشغيل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python Docs — `sqlite3` DB-API 2.0 Interface](https://docs.python.org/3/library/sqlite3.html) — التوثيق الرسمي لإدارة قواعد البيانات المدمجة في بايثون 3.12.
- [MLflow Official Docs — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) — التوثيق الرسمي لتتبع التجارب وحفظ النماذج والمعاملات في MLflow.

### ب) مصادر إضافية مختارة
- [MLflow Documentation — MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) — المرجع القياسي لتتبع التجارب، المعاملات، المقاييس، والمخرجات.
- [Python Docs — `sqlite3` DB-API 2.0 Interface](https://docs.python.org/3/library/sqlite3.html) — التوثيق الرسمي لإدارة قواعد البيانات المدمجة في بايثون 3.12.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *تسجيل المعاملات والنتائج ومقارنة التجارب البرمجية.*
- [StatQuest — Machine Learning (قائمة تشغيل شاملة، 106 دروس)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN)* — *شرح منهجي لخوارزميات تعلّم الآلة والتقييم والتحقق والإحصاء التطبيقي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت متتبع تجارب كاملاً بقاعدة بيانات `SQLite` في الذاكرة (`:memory:`) يدعم جداول `experiments` و`runs` و`params` و`metrics` و`artifacts`، يسجل 4 تجارب متنوعة لنموذج تصنيف، يستخرج أفضل تشغيل، ويطبع جدول مقارنة مفصّلاً.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/experiment_tracker.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تصفية التجارب ضمن سقف الكمون ومقارنة تشغيلين (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين `experiments` و`runs` و`params` و`metrics` و`artifacts`.
- [ ] استخراج أفضل تشغيل برمجياً وفق اتجاه التحسين (`maximize` أو `minimize`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/experiment_tracker.py`](examples/experiment_tracker.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-testing-and-reproducibility/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-data-and-model-versioning/README.md)
