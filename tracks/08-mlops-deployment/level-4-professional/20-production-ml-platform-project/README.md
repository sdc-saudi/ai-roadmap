[⬅️ المحطة السابقة](../19-governance-and-release-gates/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [مشروع المستوى ➡️](../project-scalable-model-serving-platform/README.md)

---

# المحطة 20 — `Production ML platform project` | مشروع منصة تعلّم آلي إنتاجية متكاملة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/20-production-ml-platform-project/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — الحوكمة وبوابات الإطلاق الإنتاجي](../19-governance-and-release-gates/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_ml_platform.py`](examples/production_ml_platform.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في نهاية مسار عمليات التعلّم الآلي، تتكامل كافة الطبقات المستقلة ضمن **منصة تعلّم آلي إنتاجية موحدة (`Unified Production ML Platform`)**: تبدأ بقراءة الخصائص الفورية من مخزن `SQLite` مع فحص `TTL` وحماية الأسرار وتنقيح السجلات، مروراً بالتقديم الموزع وتوجيه الإصدارات (`Stable / Canary`) وقياس التوسع، وصولاً إلى مراقبة الانحراف (`PSI`) والتراجع الكناري التلقائي وتحفيز خط إعادة التدريب عند الحاجة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ربط **مخزن الخصائص (`Feature Store`)** مع بوابة **إدارة الأسرار وتنقيح السجلات** في خط استدلال موحد.
2. إدارة **سجل النماذج (`Model Registry`)** وتوزيع المرور بين النسخة المستقرة والنسخة الكنارية.
3. حساب مؤشرات **التوسع والكمون (`p95`) ومعدل الانحراف (`PSI`) والتكلفة (`$/1M`)** لحظياً.
4. تفعيل **حلقة الاسترداد الذاتي (`Self-Healing Loop`)**: تراجع كناري آلي عند تدهور الأخطاء أو تحفيز `Retraining Job` عند ارتفاع الانحراف.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية منصة `MLOps` المتكاملة (End-to-End Platform)

```mermaid
flowchart LR
    SEC["1. Secret Vault + Log Redactor"] --> FS["2. SQLite Feature Store<br/>(Online Lookup + TTL Check)"]
    FS --> SRV["3. Versioned Serving + Autoscaler<br/>(Stable vs Canary)"]
    SRV --> MON["4. Drift & SLO Monitor<br/>(PSI + Error Rate + p95)"]
    MON -- "Canary Breach" --> RB["5a. Auto-Rollback Canary"]
    MON -- "PSI >= 0.25" --> DAG["5b. Trigger Retraining DAG"]
```

### شروط التشغيل المستقر للمنصة

| المحور | البوابة الآلية | الإجراء التلقائي عند الإخلال |
| :--- | :--- | :--- |
| **حداثة الخصائص والأمان** | `TTL <= max_ttl` وتنقيح 100% من الأسرار | استخدام قيمة احتياطية وإصدار تنبيه + حجب تسرب السجل |
| **استقرار النشر الكناري** | `canary_error_rate <= 0.02` و`p95 <= 160ms` | تراجع فوري إلى `canary_pct = 0%` للنسخة المستقرة |
| **صحة التوزيع الإحصائي** | `PSI < 0.25` مقارنة ببيانات المرجع | إدراج تشغيل إعادة تدريب في طابور التنسيق `DAG` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| بناء كل أداة (مخزن خصائص، مراقبة، تراجع، إعادة تدريب) كجزيرة معزولة | تأخر الاستجابة للحوادث لساعات بسبب التدخل اليدوي بين الأنظمة | ربط المراقبة مباشرة ببوابات التراجع وطابور إعادة التدريب عبر عقود بيانات موحدة |
| إغفال حساب تكلفة الوحدة ومؤشر `p95` أثناء اختبارات التكامل | اكتشاف البطء أو تجاوز الميزانية بعد فتح المنصة لجميع المستخدمين | تضمين ملخص المنصة (`Platform Snapshot`) الذي يجمع الجودة والأمان والكمون و`$/1M` في فحص واحد |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — النظرة الشاملة لربط جمع البيانات والتدريب والنشر والمراقبة في نظام موحد.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — المعمارية الكاملة لمنصات التعلم الآلي في بيئة الإنتاج الواقعية.

### ب) مصادر إضافية مختارة
- [Google Cloud — MLOps: Continuous Delivery and Automation Pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — المرجع القياسي لمستويات نضج MLOps وأتمتة إعادة التدريب والنشر.
- [Prometheus Documentation — Overview & Metrics](https://prometheus.io/docs/introduction/overview/) — مبادئ جمع مؤشرات الأداء والكمون والتنبيه المستمر.


### ج) شروحات فيديو مختارة (YouTube)
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *تصميم منصة MLOps متكاملة من الاستقبال حتى التشغيل والمراقبة.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *ربط كافة مكونات النشر الآلي والمراقبة وإعادة التدريب.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ التطبيق منصة `ProductionMLPlatform` متكاملة تمر بأربعة سيناريوهات واقعية: استدلال مستقر منقّح السجلات، تراجع كناري تلقائي عند ارتفاع الأخطاء، رصد انحراف `PSI` وتحفيز إعادة التدريب، ثم استخراج تقرير المنصة النهائي شاملةً الكمون والتكلفة والتنبيهات.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/production_ml_platform.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة الحوكمة المسبقة وفحص صحة التوصيل للمنصة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] استيعاب ترابط مخزن الخصائص، الأمان، التقديم الموزع، المراقبة، وإعادة التدريب في دورة مغلقة.
- [ ] التحقق من عمل التراجع الكناري التلقائي وتحفيز إعادة التدريب عند الانحراف.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/production_ml_platform.py`](examples/production_ml_platform.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الانتقال لتتويج المسار عبر [مشروع المستوى المحترف — منصة قابلة للتوسع لتقديم النماذج](../project-scalable-model-serving-platform/README.md).

---

[⬅️ المحطة السابقة](../19-governance-and-release-gates/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [مشروع المستوى ➡️](../project-scalable-model-serving-platform/README.md)
