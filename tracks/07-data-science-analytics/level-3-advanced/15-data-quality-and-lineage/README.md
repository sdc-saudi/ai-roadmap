[⬅️ المحطة السابقة](../14-advanced-sql-and-data-modeling/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-cohort-or-forecasting-analysis/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-analytics-engineering-and-reproducibility/README.md)

---

# المحطة 15 — `Data quality and lineage` | جودة البيانات وتتبع مصدرها (Lineage)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/15-data-quality-and-lineage/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — SQL المتقدمة ونمذجة البيانات](../14-advanced-sql-and-data-modeling/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/data_contracts_and_lineage.py`](examples/data_contracts_and_lineage.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يتغير رقم في لوحة المدير التنفيذي فجأة، هل الخطأ في الكود، أم في تأخر جدول المصدر، أم في عمود خصم دخل بقيمة سالبة؟  
تحل **عقود جودة البيانات (`Data Contracts`)** المشكلة بمنع مرور البيانات التالفة عبر اختبارات آلية (`Uniqueness, Not Null, Referential Integrity, Freshness SLA`)، بينما يكشف **تتبع مصدر البيانات (`Column & Table Lineage`)** الجذر السببي والأثر التفجيري (`Blast Radius`) لأي عطل في ثوانٍ.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ **عقد بيانات (`Data Contract`)** يفحص التفرد، عدم الفراغ، حدود القيم، التكامل المرجعي (`FK`)، وحداثة البيانات (`SLA`).
2. بناء رسم بياني موجه (**`Lineage DAG`**) يربط الأعمدة الخام بجداول طبقة التجهيز (`Staging`) والحقائق (`Facts`) ولوحات المؤشرات النهائية.
3. تشغيل تحليل **الأثر التفجيري (`Downstream Blast Radius`)** لمعرفة كل التقارير المتأثرة قبل تعديل عمود خام.
4. تشغيل **التتبع العكسي للمصدر (`Upstream Root Cause`)** عند اكتشاف انحراف في أي مؤشر نهائي.

---

## 3. الشرح المفاهيمي والتقني المركز

### رسم تتبع مصدر البيانات (Column-Level Lineage DAG)

```mermaid
flowchart LR
    RD["raw_orders.discount_sar"] --> SN["stg_orders.net_amount_sar"]
    RU["raw_users.customer_id"] --> DC["dim_customers.customer_id"]
    SN --> FCT["fct_daily_revenue.net_gmv_sar"]
    DC --> FCT
    FCT --> KPI["exec_kpi_mart.net_mrr_sar"]
    FCT --> BRD["finance_board_pack.q_revenue"]
```

### الأبعاد الستة لعقود جودة البيانات

| البُعد (`Dimension`) | مثال الاختبار الآلي | أثر إغفاله |
| :--- | :--- | :--- |
| **التفرد (`Uniqueness`)** | `unique(order_id)` | تكرار احتساب المبيعات مرتين في اللوحات |
| **الاكتمال (`Completeness`)** | `not_null(net_amount_sar)` | انخفاض مصطنع في الإيراد بسبب صفوف فارغة |
| **الصلاحية (`Validity`)** | `net_amount_sar >= 0` | أرقام سالبة تقلب متوسط السلة والأرباح |
| **التكامل المرجعي (`Integrity`)** | `customer_id in dim_customers` | اختفاء طلبات من تقارير المدن والشرائح عند عمل `INNER JOIN` |
| **الحداثة (`Freshness SLA`)** | `age_hours <= 6.0` | اتخاذ قرارات تنفيذية على بيانات أسبوعية قديمة متجمدة |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| ترك لوحة ذكاء الأعمال (`BI`) تتحدث حتى لو فشل تحميل بيانات المصدر ليلاً | يرى التنفيذيون هبوطاً بنسبة 90% ويظنون أن الشركة تنهار | إيقاف نشر المخرجات (`Circuit Breaker`) عند فشل فحص الحداثة `Freshness SLA` |
| حذف أو إعادة تسمية عمود خام دون مراجعة شجرة الاعتمادية | تتعطل لوحات وتقارير مالية في الصباح دون سابق إنذار | فحص `trace_downstream_blast_radius` قبل أي تعديل في المخطط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [OpenLineage — Open Standard for Data Lineage](https://openlineage.io/docs/) — المعيار المفتوح لتوثيق وتتبع مسارات الجداول والأعمدة عبر خطوط البيانات.
- [Great Expectations — Data Quality Concepts](https://docs.greatexpectations.io/docs/core/introduction/gx_overview) — منهجية كتابة اختبارات عقود البيانات والتنبيه الآلي عند خرق الجودة.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *مراقبة جودة البيانات ومنع أخطاء التدفق الصامتة.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *تتبع مصدر البيانات وسلالتها عبر مراحل المعالجة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ السكربت محرك عقود بيانات يختبر 5 شروط جودة على حالة سليمة وحالة تالفة، ثم يستخدم `LineageDAG` لتحديد اللوحات المتأثرة من `raw_orders.discount_sar` وتتبع جذور `exec_kpi_mart.net_mrr_sar`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/data_contracts_and_lineage.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة نشر صارمة وكشف الحلقات (`Cycle Detection`) في شجرة Lineage (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تغطية عقود الجودة الخمسة قبل اعتماد أي جدول تحليلي.
- [ ] القدرة على تتبع المسار الصاعد (`Upstream`) والهابط (`Downstream`) لأي عمود.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/data_contracts_and_lineage.py`](examples/data_contracts_and_lineage.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../14-advanced-sql-and-data-modeling/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-cohort-or-forecasting-analysis/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-analytics-engineering-and-reproducibility/README.md)
