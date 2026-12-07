[⬅️ المحطة السابقة](../18-model-governance-and-audit/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-ml-case-study/README.md)

---

# المحطة 19 — `Production model validation` | التحقق من النماذج في بيئة الإنتاج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/19-production-model-validation/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 18 — حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_validation_drift.py`](examples/production_validation_drift.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أداء النموذج لا يتجمد عند لحظة النشر؛ فتغير سلوك العملاء أو المواسم يسبّب **انحراف البيانات (`Data Drift`)**، وتغيّر العلاقة بين المدخلات والنتيجة يسبّب **انحراف المفهوم (`Concept Drift`)**.

تشرح هذه المحطة آليات التحقق الحي قبل استبدال نموذج الإنتاج: قياس **`PSI`** و**اختبار `KS`**، وتشغيل بوابة **`Shadow / Champion-Challenger Validation`** التي تتحقق من الجودة وزمن `p95` واستقرار التوزيع قبل أي ترقية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين انحراف توزيع المدخلات (`Data Drift`) وانحراف العلاقة الهدفية (`Concept Drift`).
2. حساب مؤشر استقرار السكان (**`PSI`**) وإحصائية **`KS`** لاكتشاف الانحرافات الحرجة مبكراً.
3. تفسير عتبات `PSI` القياسية (`< 0.10` مستقر، `0.10–0.25` للمراقبة، `>= 0.25` انحراف حرج).
4. بناء بوابة ترقية **`Champion vs Challenger`** في وضع الظل (`Shadow Mode`) وفق جودة التنبؤ والزمن والانحراف.

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابة التحقق الحي (`Shadow Mode + Drift Gate`)

```mermaid
flowchart LR
    TRAF["حركة المرور الحية"] --> CHAMP["Champion (يخدم المستخدم)"]
    TRAF --> CHALL["Challenger (Shadow — يسجّل فقط)"]
    TRAF --> DRIFT["فحص PSI & KS مقابل التدريب"]
    CHAMP --> GATE{"بوابة الترقية: PSI < 0.25 & Lift >= 1% & p95 <= SLO"}
    CHALL --> GATE
    DRIFT --> GATE
    GATE -- "نعم" --> PROM["PROMOTE Challenger"]
    GATE -- "لا" --> REJ["REJECT + تنبيه إعادة تدريب"]
```

### جدول تفسير مؤشر استقرار السكان (`PSI`)

| قيمة `PSI` | الدلالة التشغيلية | الإجراء الموصى به |
| :---: | :--- | :--- |
| `< 0.10` | التوزيع مستقر ومتطابق مع التدريب | الاستمرار في التشغيل الطبيعي |
| `0.10 – 0.25` | انحراف متوسط ملحوظ | مراقبة دقة الشرائح ومراجعة الميزات المتغيرة |
| `>= 0.25` | **انحراف حرج (`Critical Shift`)** | إيقاف ترقية النماذج العمياء وإطلاق إعادة تدريب مقيّمة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترقية نموذج `Challenger` فقط لأن نتيجته في التحقق غير المتصل كانت أعلى | قد يخرق زمن `p95` أو يصدر قرارات مضطربة على توزيع حالي منزاح | تمريره أولاً عبر وضع الظل (`Shadow`) وبوابة `PSI + SLO` |
| إغفال انقسام الفئات الصفرية في `PSI` عند تغيّر النطاق | حدوث `log(0)` أو انهيار الحساب عند ظهور قيم في خانات فارغة | استخدام تقريب حدودي صغير `max(1e-4, prop)` داخل كل خانة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — سلسلة متخصصة في التحقق الإنتاجي ومراقبة الانحراف واستدامة النماذج بعد النشر.
- [Machine Learning Specialization](https://www.deeplearning.ai/specializations/machine-learning) — التأسيس المتكامل لمفاهيم التعلّم الخاضع للإشراف والتقييم.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس تطبيقية في بناء خطوط تعلّم الآلة واختبارها.

### ب) مصادر إضافية مختارة
- [Evidently AI — Data Drift & ML Monitoring Guide](https://www.evidentlyai.com/ml-in-production/data-drift) — دليل مفصل لمقاييس PSI وKS وكشف انحراف البيانات والتنبؤات.
- [Google Cloud — MLOps: Continuous Delivery and Automation Pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — المرجع المعماري لبوابات التحقق المستمر ونماذج Champion/Challenger.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *قياس انحراف البيانات والتنبؤات ومقارنة النموذج المرشح بالإنتاجي.*
- [StatQuest — Cross Validation Fundamentals](https://www.youtube.com/watch?v=fSytzGwwBVw) *(EN)* — *اختبارات التحقق قبل الترقية إلى البيئة الحية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب السكربت مؤشري `PSI` و`KS` لبيانات مستقرة مقابل بيانات منزاحة، ثم يطبّق بوابة `shadow_promotion_gate` لإصدار قرار الترقية أو الرفض.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/production_validation_drift.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مراقب انحراف التوقعات (Prediction Drift) واختبار خرق SLO (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب وتفسير `PSI` و`KS` عملياً بين بيانات التدريب والبيانات الحية.
- [ ] تطبيق شروط بوابة `Shadow Validation` قبل الترقية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/production_validation_drift.py`](examples/production_validation_drift.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-model-governance-and-audit/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-ml-case-study/README.md)
