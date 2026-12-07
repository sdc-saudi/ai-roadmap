[⬅️ المحطة السابقة](../16-analytics-engineering-and-reproducibility/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-decision-frameworks/README.md)

---

# المحطة 17 — `Metrics governance` | حوكمة مؤشرات الأداء

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تدقيق تعريفات + ورقة عمل) |
| **المتطلب السابق** | [المحطة 16 — هندسة التحليلات وقابلية التكرار](../16-analytics-engineering-and-reproducibility/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/metrics_governance_auditor.py`](examples/metrics_governance_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أكثر أزمة تهز ثقة الإدارة في فريق البيانات ليست عطل خادم، بل دخول ثلاثة مدراء للاجتماع بثلاثة أرقام مختلفة للـ «إيراد الشهري» أو «معدل التسرب»!  
تعالج **حوكمة مؤشرات الأداء (`Metrics Governance`)** هذا التشرذم عبر **طبقة دلالية موحدة (`Semantic Layer`)**، ومالك مسؤول لكل مؤشر (`Metric Owner`)، وتوثيق صريح للحبيبة والاستثناءات (الضريبة، الاسترجاع، التجريبي)، ودرجات اعتماد واضحة (`Gold / Silver / Draft`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. رصد **انحراف تعريفات المؤشرات (`Metric Drift`)** بين أقسام المالية والنمو والمنتج.
2. تصميم **بطاقة مواصفة رسمية للمؤشر (`Canonical Metric Spec`)** تشمل المالك، الحبيبة، الصيغة المعتمدة، وشروط الشمول والاستبعاد.
3. تصنيف التقارير وفق مستويات الاعتماد (**`Gold`**، **`Silver`**، **`Draft`**) لمنع تسرب أرقام تجريبية لاجتماعات القيادة.
4. توحيد مصدر الحقيقة (`Single Source of Truth`) في الطبقة الدلالية بدلاً من تكرار معادلات متباينة داخل أدوات العرض.

---

## 3. الشرح المفاهيمي والتقني المركز

### حوكمة المؤشرات عبر الطبقة الدلالية الموحدة (`Semantic Layer`)

```mermaid
flowchart LR
    M1["Finance Local SQL<br/>(1.42M SAR)"] -. "Conflict!" .- BOARD["Board Meeting"]
    M2["Growth Local SQL<br/>(1.76M SAR)"] -. "Conflict!" .- BOARD
    SEM["Certified Gold Semantic Layer<br/>(Single SQL + Owner + Grain)"] --> BI["BI Dashboards & Finance"]
    SEM --> BOARD
```

### مستويات اعتماد المؤشرات (`Metric Certification Tiers`)

| المستوى | الوصف والصلاحية | متطلبات الاعتماد |
| :--- | :--- | :--- |
| **`Gold` (معتمد رسمياً)** | مصرح به لمجلس الإدارة والتقارير المالية وأهداف `OKRs` | مالك معرّف + اختبارات جودة + مراجعة مالية وهندسية + موحّد في الطبقة الدلالية (`Semantic Layer`) |
| **`Silver` (مختبر تشغيلياً)** | مخصص لفرق المنتج والعمليات | تعريف موثّق وحبيبة واضحة + اختبارات تلقائية دورية |
| **`Draft` (استكشافي)** | لتحليل مؤقت أو فرضية قيد الاختبار | يُحظر وضعه في لوحات الإدارة التنفيذية دون وسم واضح |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره المؤسسي | الحل الصحيح |
| :--- | :--- | :--- |
| كتابة تعريف الإيراد أو المستخدم النشط (`Active User`) داخل كل لوحة Power BI / Tableau على حدة | تظهر 3 أرقام مختلفة ويفقد الفريق مصداقيته | نقل جميع التعريفات إلى طبقة دلالية موحدة أو `Mart` معتمد واحد |
| وجود مؤشر مهم دون `Metric Owner` محدد | عند تغير منطق الدفع أو الفوترة لا يحدّث أحد المعادلة | إلزام كل مؤشر `Gold` بمالك بالاسم والدور الوظيفي وتاريخ آخر مراجعة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [dbt Semantic Layer & MetricFlow Overview](https://docs.getdbt.com/docs/build/about-metricflow) — مرجع عملي لبناء طبقة مؤشرات مركزية موحدة تمنع تضارب الحسابات.
- [Data Governance Institute — Data Governance Basics](https://datagovernance.com/the-data-governance-basics/) — أساسيات الحوكمة والمسؤولية والسياسات المرجعية للبيانات والمؤشرات.


### ج) شروحات فيديو مختارة (YouTube)
- [أحمد الدسوقي — Power BI وPower Query والمشاريع العملية](https://www.youtube.com/watch?v=LuUU5SiB2XU) *(عربي)* — *توحيد تعريفات المؤشرات ومنع تضارب الحسابات في التقارير.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *مبادئ الحوكمة المؤسسية وتوحيد مصادر الحقيقة للبيانات.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

تقارن الأداة تعاريف 3 أقسام (`Finance` و`Growth` و`Product`) لمؤشر `Net MRR` مقابل المواصفة الذهبية المعتمدة، وتكتشف الفجوات الضريبية والاسترجاعية وغياب المالك وفارقاً قدره `340,000 SAR`.

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جداول التحليل والقرار.
2. شغّل أداة التدقيق والنمذجة البرمجية محلياً:
   ```bash
   python3 examples/metrics_governance_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تدقيق مؤشر معدل التسرب (`Logo Churn`) وتوحيد مواصفته الذهبية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] القدرة على تشخيص أسباب تضارب الأرقام بين الأقسام (`Tax, Refunds, Grain, Trial`).
- [ ] إعداد بطاقة مواصفة `Gold` كاملة بمالك وحبيبة ومعادلة موحدة.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/metrics_governance_auditor.py`](examples/metrics_governance_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-analytics-engineering-and-reproducibility/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-decision-frameworks/README.md)
