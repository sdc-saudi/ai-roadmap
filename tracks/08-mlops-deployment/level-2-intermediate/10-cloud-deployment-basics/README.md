[⬅️ المحطة السابقة](../09-model-registry-and-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-cicd-model-deployment/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-orchestration-and-scheduled-retraining/README.md)

---

# المحطة 10 — `Cloud deployment basics` | أساسيات النشر السحابي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/10-cloud-deployment-basics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تشغيل حاوية النموذج على السحابة (`Kubernetes` أو خدمات الحاويات المدارة) يتطلب التخطيط لاستبدال الإصدار العامل دون قطع الخدمة عن المستخدمين (**Zero-Downtime Deployment**).  
يعتمد ذلك على ركيزتين: تعريف **مواصفات الموارد والمجسات الصحية (`Readiness & Liveness Probes`)** في ملف النشر السحابي، واختيار استراتيجية الإطلاق المناسبة—مثل **التحديث المتدحرج (`Rolling Update`)** أو **النشر الأزرق/الأخضر (`Blue/Green Deployment`)**—التي تحوّل حركة المرور فقط بعد نجاح مجس الجاهزية بالكامل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التحقق الآلي من ملف النشر السحابي (`Deployment Manifest`): تعدد النسخ (`replicas >= 2`)، حدود الذاكرة والمعالج، ومجسات الصحة.
2. التمييز العملي بين استراتيجية **Blue/Green** (تبديل فوري آمن) واستراتيجية **Rolling Update** (`maxUnavailable=0`).
3. محاكاة سلوك `startupProbe` و`readinessProbe` و`livenessProbe` لحماية المستخدمين من الطلبات الفاشلة أثناء الإقلاع.
4. إيقاف التحويل تلقائياً عند فشل مجس الجاهزية للنسخة الجديدة مع ضمان **صفر طلبات ساقطة (`0 Dropped Requests`)**.

---

## 3. الشرح المفاهيمي والتقني المركز

### مقارنة استراتيجيات النشر السحابي (Blue/Green vs Rolling)

```mermaid
flowchart LR
    LB["Load Balancer<br/>Active Traffic"] -->|"100% Initially"| BLUE["Blue Revision (v1)<br/>2 Ready Replicas"]
    NEW["Green Revision (v2)<br/>Booting..."] --> PROBE{"Readiness Probe<br/>/ready == 200?"}
    PROBE -- "Pass" --> SW["Switch Traffic 100% -> Green<br/>0 Dropped Requests"]
    PROBE -- "Fail" --> ABORT["Abort Rollout -> Keep 100% on Blue"]
```

### دور المجسات الثلاثة ومقارنة الاستراتيجيات

| العنصر | الوظيفة الأساسية | أثر غيابه في الإنتاج |
| :--- | :--- | :--- |
| **`readinessProbe`** | يحدد متى يبدأ الموازن بإرسال الطلبات للنسخة | وصول طلبات استدلال لنموذج لم يُنهِ تحميل الأوزان (`503`) |
| **`livenessProbe`** | يعيد تشغيل الحاوية إذا تجمدت العملية داخلياً | بقاء حاوية عالقة تستهلك الموارد دون استجابة |
| **`Blue/Green`** | بيئتان متوازيتان وتبديل ذري سريع + رجوع فوري | يتطلب ضعف الموارد مؤقتاً لكن التراجع فوري |
| **`Rolling Update`** | استبدال النسخ تدريجياً (`maxUnavailable=0`) | يستهلك موارد أقل مع بقاء خليط مؤقت من النسختين |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نشر نسخة وحيدة (`replicas: 1`) بدون `maxUnavailable: 0` | انقطاع كامل للخدمة في كل تحديث أو إعادة تشغيل | تشغيل نسختين على الأقل مع ضمان عدم خفض السعة الجاهزة |
| عدم تحديد `resources.limits` للحاوية في السحابة | استهلاك نموذج واحد لذاكرة الخادم كاملة وإسقاط خدمات مجاورة (`OOMKill`) | ضبط `requests` و`limits` للمعالج والذاكرة داخل المانيفست |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، تتبع التجارب، الاختبارات، وأتمتة نشر النماذج.

### ب) مصادر إضافية مختارة
- [Kubernetes Docs — Deployments & Rolling Updates](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) — المرجع الرسمي لإدارة النسخ المتعددة والتحديثات المتدحرجة والتراجع.
- [Kubernetes Docs — Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/) — الدليل القياسي لضبط مجسات الجاهزية والحياة في الخدمات السحابية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *أساسيات نشر الحاويات وإدارة الفحوصات الصحية على السحابة.*
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *خطوات نشر الخدمات الذكية على البنية السحابية من الصفر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدقّق السكربت في مواصفات ملف النشر السحابي (النسخ الاحتياطية، حدود الموارد، والمجسات)، ثم يحاكي استراتيجيتي **Blue/Green** و**Rolling Update** عبر حالات صحية وفاشلة لإثبات الحفاظ على استمرارية الخدمة بصفر طلبات مفقودة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/cloud_deploy_sim.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة وضع التدرج التدريجي (`Canary 10% -> 50% -> 100%`) ومراقب الأخطاء (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من متطلبات الجاهزية العالية والمجسات في ملفات النشر السحابي.
- [ ] فهم آلية عمل `Blue/Green` و`Rolling Update` دون إسقاط طلبات.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لبناء [مشروع المستوى المتوسط — `CI/CD model deployment`](../project-cicd-model-deployment/README.md) قبل الانتقال إلى [المحطة 11](../../level-3-advanced/11-orchestration-and-scheduled-retraining/README.md).

---

[⬅️ المحطة السابقة](../09-model-registry-and-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-cicd-model-deployment/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-orchestration-and-scheduled-retraining/README.md)
