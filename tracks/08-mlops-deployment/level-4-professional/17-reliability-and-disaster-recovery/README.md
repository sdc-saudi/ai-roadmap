[⬅️ المحطة السابقة](../16-scalable-serving-and-autoscaling/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../18-cost-and-performance-optimization/README.md)

---

# المحطة 17 — `Reliability and disaster recovery` | الاعتمادية والتعافي من الكوارث

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/17-reliability-and-disaster-recovery/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — التقديم القابل للتوسع والتوسع التلقائي](../16-scalable-serving-and-autoscaling/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تفرض الأنظمة الحيوية الجاهزة للإنتاج التزامات توفر دقيقة (`99.9%` أو `99.95%` SLO) لا تسمح بتوقف الخدمة عند تعطل منطقة سحابية كاملة أو نشر نسخة نموذج معطوبة.  
ترتكز هندسة الاعتمادية والتعافي من الكوارث (`Reliability & DR`) على أربع دعائم: **التحويل التلقائي بين المناطق (`Multi-Region Failover`)**، ضبط أهداف **زمن الاستعادة (`RTO`) ونقطة الاستعادة (`RPO`)**، قياس **معدل احتراق ميزانية الأخطاء (`Error-Budget Burn Rate`)**، وإجراء **تدريبات التراجع الآلي للإصدارات التجريبية (`Canary Auto-Rollback Drills`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. محاكاة **التحويل التلقائي متعدد المناطق (`Multi-Region Failover`)** عند تعطل المنطقة الرئيسية وتوجيه المرور للمنطقة الاحتياطية.
2. حساب ومقارنة **زمن الاستعادة الفعلي (`RTO`)** و**فقدان البيانات (`RPO`)** مقابل حدود الاتفاقية المعتمدة.
3. تطبيق معادلة **معدل احتراق ميزانية الأخطاء (`Multi-Window Burn Rate`)** لإصدار تنبيهات `PAGE` و`TICKET`.
4. تنفيذ **محاكي التراجع التلقائي للنشر الكناري (`Automated Canary Rollback Drill`)** لإيقاف الترقية فوراً عند تدهور الأخطاء أو الكمون.

---

## 3. الشرح المفاهيمي والتقني المركز

### منظومة الاعتمادية والاسترداد (Multi-Region DR & Canary Guard)

```mermaid
flowchart LR
    DNS["Global Traffic Router"] --> R1["Primary Region (me-central-1)"]
    DNS --> R2["Secondary Region (eu-west-1)"]
    R1 -- "Outage / Health Fail" --> FO["Failover Within RTO <= 30s"]
    FO --> R2
    CAN["Canary Rollout (5% -> 25% -> 50%)"] --> BURN{"Error Budget Burn > 14.4x<br/>or Canary Fault?"}
    BURN -- "Yes" --> RB["Auto-Rollback to 0% Stable"]
    BURN -- "No" --> PROM["Promote 100%"]
```

### مصفوفة أهداف الاعتمادية والتنبيه

| المؤشر | التعريف | القيمة المرجعية الشائعة |
| :--- | :--- | :--- |
| **`RTO`** (Recovery Time Objective) | أقصى زمن مسموح لاستعادة الخدمة بعد العطل | `<= 30` ثانية في التحويل التلقائي |
| **`RPO`** (Recovery Point Objective) | أقصى فاصل بيانات مفقود قبل آخر نسخ احتياطي | `<= 5` ثوانٍ للنسخ المتزامن |
| **`Burn Rate > 14.4x`** | استهلاك ميزانية خطأ شهر كامل خلال أقل من ساعتين | إنذار فوري (`PAGE / SEV1`) وتجميد الإطلاقات |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| وجود خطة تعافٍ مكتوبة دون تجربة عملية دورية (`DR Drill`) | فشل النسخة الاحتياطية أو تأخر DNS أثناء الكارثة الحقيقية | أتمتة تدريبات Failover وCanary Rollback والتحقق من `RTO/RPO` رقمياً |
| ترقية النشر الكناري بجدول زمني ثابت دون فحص معدل الاحتراق | تعميم نموذج معطوب على 100% من المستخدمين بصمت | ربط كل خطوة ترقية (`5% -> 25%`) ببوابة توقف وتراجع فوري |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — استراتيجيات التوافر العالي والتدرج الآمن في نشر وتحديث النماذج.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — اختبار الاعتمادية وبناء بوابات التراجع السريع في أنظمة التعلم الآلي.

### ب) مصادر إضافية مختارة
- [Google SRE Book — Embracing Risk & Error Budgets](https://sre.google/sre-book/embracing-risk/) — الأساس الهندسي لميزانية الأخطاء ومعدلات الاحتراق.
- [AWS Well-Architected — Reliability Pillar](https://docs.aws.amazon.com/wellarchitected/latest/reliability-pillar/welcome.html) — تصميم التحويل متعدد المناطق وضبط أهداف RTO وRPO.


### ج) شروحات فيديو مختارة (YouTube)
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *تطبيق استراتيجيات النشر الآمن والتعافي التلقائي عند الأعطال.*
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *حماية موثوقية الخدمة وتقليص أثر الأعطال عبر الرجوع الآلي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يجمع التطبيق أربعة مكونات عملية: محاكي التحويل بين منطقتين (`me-central-1` و`eu-west-1`)، حاسبة امتثال `RTO/RPO`، مراقب احتراق ميزانية الأخطاء، ومحاكي تمرين تراجع الكناري التلقائي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/reliability_dr_simulator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تمرين تدهور المنطقة الاحتياطية ونفاد ميزانية الأخطاء (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين `RTO` (زمن الاستعادة) و`RPO` (الحد الأقصى لفقدان البيانات).
- [ ] حساب معدل احتراق ميزانية الأخطاء واتخاذ قرار الترقية أو التراجع الكناري آلياً.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-scalable-serving-and-autoscaling/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../18-cost-and-performance-optimization/README.md)
