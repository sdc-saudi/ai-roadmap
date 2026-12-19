[⬅️ المحطة السابقة](../08-cicd-for-ml/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-cloud-deployment-basics/README.md)

---

# المحطة 09 — `Model registry and pipelines` | سجل النماذج وخطوط التشغيل (Pipelines)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/09-model-registry-and-pipelines/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/model_registry_fsm.py`](examples/model_registry_fsm.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

بعد نجاح التدريب وتمرير اختبارات التكامل المستمر (`CI`)، لا يُرفع ملف النموذج عشوائياً إلى خادم الإنتاج؛ بل يمرّ عبر **سجل النماذج (`Model Registry`)** الذي يدير دورة حياة كل إصدار عبر آلة حالات منضبطة (**Lifecycle State Machine**): `None → Staging → Production → Archived`.  
يفصل السجل الاحترافي بين أرقام الإصدارات الثابتة (`v1` و`v2` و`v3`) وبين المؤشرات الحية (**Aliases** مثل `@champion` و`@challenger`)، مما يجعل الترقية والتراجع التلقائي (`Automated Rollback`) عمليتين ذريتين وآمنتين.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق آلة حالات صارمة (`State Machine`) تمنع القفز المباشر إلى الإنتاج قبل المرور بمرحلة `Staging`.
2. اشتراط بيانات اعتماد وتوثيق صريحة عند الترقية (`approved_by` و`ticket_id` و`eval_f1`).
3. إدارة المؤشرات الديناميكية (`@champion` و`@challenger`) وأرشفة النسخة السابقة تلقائياً عند ترقية نسخة جديدة.
4. تنفيذ **التراجع الآلي (`Automated Rollback`)** وإعادة `@champion` للنسخة المؤرشفة السابقة عند ارتفاع معدل أخطاء الإنتاج.

---

## 3. الشرح المفاهيمي والتقني المركز

### آلة حالات سجل النماذج والتراجع الآلي (Model Registry FSM)

```mermaid
stateDiagram-v2
    [*] --> None: Register Model Version
    None --> Staging: CI Passed
    Staging --> Production: Approval Metadata + Alias @champion
    Production --> Archived: Replaced by Newer Version
    Production --> Archived: Auto-Rollback on Error Spike
    Archived --> Production: Rollback Restores @champion
```

### قواعد الانتقال والمؤشرات في سجل النماذج

| المفهوم | القاعدة القياسية | الفائدة التشغيلية |
| :--- | :--- | :--- |
| **منع القفز (`No Skip`)** | لا انتقال من `None` إلى `Production` مباشرة | يضمن فحص النموذج في بيئة `Staging` قبل وصول زيارات العملاء |
| **المؤشرات (`Aliases`)** | الخدمة تقرأ `@champion` لا رقم `v2` المكتوب داخل الكود | الترقية والتراجع بتحديث المؤشر دون تعديل كود الاستدلال |
| **أرشفة ذرية (`Atomic Swap`)** | ترقية `v2` إلى `Production` تؤرشف `v1` تلقائياً | وجود نسخة وحيدة نشطة في الإنتاج مع حفظ خط رجعة جاهز |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| كتابة رقم النسخة الصلب `v1.4` داخل كود التطبيق بدلاً من `@champion` | الحاجة لإعادة نشر الكود عند كل تحديث أو تراجع للنموذج | فصل المرجع عبر `Aliases` وتحديث المؤشر داخل السجل |
| حذف النسخة السابقة بمجرد إطلاق نسخة جديدة | استحالة التراجع السريع عند اكتشاف خطأ في الإنتاج | نقل النسخة السابقة إلى `Archived` وإبقاؤها جاهزة للتراجع الفوري |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Google Cloud Architecture — MLOps Continuous Delivery Pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — مرجع معماري لأنماط التشغيل، التسجيل، والترقية المؤتمتة.
- [MLflow Official Docs — ML Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) — إدارة سجل النماذج والأسماء المستعارة (Aliases) وبوابات الترقية.

### ب) مصادر إضافية مختارة
- [MLflow Documentation — Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — المرجع الرسمي لإدارة دورة حياة النماذج والوسوم والمؤشرات.
- [Google Cloud Architecture — MLOps Continuous Delivery Pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — مرجع معماري لأنماط التشغيل، التسجيل، والترقية المؤتمتة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *إدارة دورة حياة سجل النماذج والترقية الآمنة للإنتاج.*
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — *تحديثات GitHub وسير عمل التكامل المستمر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفذ السكربت سجل نماذج بآلة حالات كاملة: يسجل `v1` و`v2`، يرفض القفز المباشر من `None` إلى `Production`، يرقّي `v1` ثم `v2` مع أرشفة `v1` وتحديث مؤشر `@champion`، ثم يحاكي ارتفاع معدل الأخطاء على `v2` لتنفيذ تراجع آلي يعيد `v1` إلى الإنتاج.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/model_registry_fsm.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مؤشر `@shadow` وحارس بطاقة النموذج قبل الترقية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلة حالات سجل النماذج (`None -> Staging -> Production -> Archived`).
- [ ] التمييز بين رقم الإصدار الثابت وبين مؤشر التشغيل `@champion`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/model_registry_fsm.py`](examples/model_registry_fsm.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-cicd-for-ml/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-cloud-deployment-basics/README.md)
