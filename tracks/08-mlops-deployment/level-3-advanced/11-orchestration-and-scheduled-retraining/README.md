[⬅️ المحطة السابقة](../../level-2-intermediate/10-cloud-deployment-basics/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../12-monitoring-and-drift-detection/README.md)

---

# المحطة 11 — `Orchestration and scheduled retraining` | التنسيق وإعادة التدريب المجدول

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/11-orchestration-and-scheduled-retraining/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 10 — أساسيات النشر السحابي](../../level-2-intermediate/10-cloud-deployment-basics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تتدهور دقة نماذج التعلّم الآلي بمرور الوقت مع تغيّر سلوك المستخدمين والبيانات الإنتاجية، لذلك لا يكفي تدريب النموذج مرة واحدة ثم نشره.  
تعتمد الأنظمة الاحترافية على **محركات تنسيق خطوط العمل (`Workflow Orchestrators`)** مثل Airflow وPrefect لإدارة دورة إعادة التدريب المجدولة والمشروطة كـ **رسم بياني موجّه لا دوري (`DAG`)** يضمن ترتيب الاعتماديات، إعادة المحاولة عند الأعطال المؤقتة (`Retries`)، ومراقبة اتفاقيات الزمن (`SLAs`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تمثيل خط إعادة تدريب متكامل بصورة **DAG** خالٍ من الدورات (`Cycle Detection`) وترتيب المهام طوبولوجياً (`Topological Sort`).
2. تنفيذ سياسة **إعادة المحاولة (`Task Retries`)** وعزل المهام المعتمدة على مهمة فاشلة (`Upstream Failure Skipping`).
3. تتبع تجاوزات الزمن التشغيلي (**`SLA Tracking`**) لكل خطوة من استخراج البيانات إلى تسجيل النموذج.
4. تصميم **محرّض إعادة تدريب ذكي (`Data-Freshness & Drift Trigger`)** يوازن بين الجدولة الزمنية وحجم البيانات الجديدة وتنبيهات الانحراف.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة إعادة التدريب المنسّقة (Retraining DAG Flow)

```mermaid
flowchart LR
    TRIG["Freshness / Schedule / Drift Trigger"] --> EXT["1. extract_features"]
    EXT --> VAL["2. validate_schema"]
    VAL --> TRN["3. train_candidate"]
    TRN --> EVL["4. evaluate_gate"]
    EVL --> REG["5. register_model"]
```

### محفزات إعادة التدريب الثلاثة في الإنتاج

| نوع المحفز | متى يُستخدم؟ | الشرط العملي الموصى به |
| :--- | :--- | :--- |
| **مجدول (`Time-Based / Cron`)** | بيانات موسمية أو تغيّر منتظم يومياً/أسبوعياً | تشغيل أسبوعي مع تحقق وجود بيانات كافية أولاً |
| **حداثة البيانات (`Data-Freshness`)** | تراكم عينات موسومة جديدة (`Ground Truth`) | بلوغ `new_labeled_rows >= 1000` أو قدم النموذج `> 24h` |
| **قائم على الانحراف (`Event / Drift`)** | انزياح مفاجئ في توزيع المدخلات أو دقة التنبؤ | ارتفاع `PSI >= 0.25` أو هبوط مقياس التقييم |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| إعادة تدريب أعمى بجدول `Cron` دون فحص جودة البيانات أو توفر التسميات | نشر نموذج أضعف من النسخة الحالية أو فشل صامت في المخطط | ربط خطوة `validate_schema` و`evaluate_gate` قبل أي تسجيل |
| غياب حدود المحاولات (`Retries`) أو مهلة اتفاقية مستوى الخدمة (`SLA`) | تعلّق المهام لساعات أو إهدار موارد الحوسبة عند تعطل مصدر بيانات | تحديد `max_retries` مع تأخير متدرج وإصدار تنبيه عند خرق مهلة `SLA` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — تصميم دورة حياة النماذج وإدارة التحديث المستمر وإعادة التدريب في الإنتاج.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — بناء خطوط البيانات والتدريب المؤتمتة وإدارة التشغيل المستمر للنماذج.

### ب) مصادر إضافية مختارة
- [Apache Airflow Documentation — DAGs & TaskFlow](https://airflow.apache.org/docs/) — المرجع القياسي لبناء الرسوم البيانية الموجهة والجدولة وإعادة المحاولة.
- [Prefect Documentation — Flows, Tasks & Retries](https://docs.prefect.io/) — تصميم خطوط تنسيق بايثون حديثة مع مراقبة الحالات والمهل الزمنية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *جدولة خطوط إعادة التدريب وتنسيق المهام المترابطة.*
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *بناء خطوط تشغيل آلية تستجيب لتحديثات البيانات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ التطبيق محرك تنسيق `DAGOrchestrator` مع ترتيب طوبولوجي (`Kahn's Algorithm`)، محاكاة تعافٍ تلقائي عبر `Retries`، فحص `SLA`، ومحرك قرار `should_trigger_retraining` يجمع بين حداثة البيانات والانحراف.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/retraining_dag_orchestrator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة جودة نموذج وإبطال الاعتماديات عند الفشل (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم الترتيب الطوبولوجي واكتشاف الدورات في الرسوم البيانية `DAG`.
- [ ] التمييز بين محفز الجدولة الزمنية ومحفز حداثة البيانات ومحفز الانحراف.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-cloud-deployment-basics/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../12-monitoring-and-drift-detection/README.md)
