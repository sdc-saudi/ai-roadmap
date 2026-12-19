[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع المستوى المحترف — `Executive analytics dashboard with lineage` | لوحة تحليلات تنفيذية مع تتبع مصدر البيانات

> **المسار:** علم البيانات والتحليل (`Data Science & Analytics`) · **المستوى:** المحترف (`Professional`)  
> **الشهادة المقترحة بعد الإنجاز:** [Google Advanced Data Analytics Certificate](https://www.coursera.org/professional-certificates/google-advanced-data-analytics) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

يمثل هذا المشروع التتويج النهائي لمسار **علم البيانات والتحليل (`Data Science & Analytics`)**: بناء **لوحة تحليلات تنفيذية موثوقة مدعومة بتتبع مصدر البيانات (`Executive Analytics Dashboard with Lineage`)**.  
النظام النهائي يعالج البيانات الخام عبر طبقات `dbt-style` حتمية (`raw → stg → mart`)، ويمررها على عقود الجودة الآلية، ويحفظ مواصفات المؤشرات الذهبية المعتمدة (`Semantic Registry`)، مع شجرة `Lineage` على مستوى الأعمدة ومذكرة قرار تنفيذية بصيغة `BLUF / SCQA`.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    RAW["Raw Sources<br/>(Orders + Customers)"] --> STG["Staging Layer<br/>(Deduplicate + Net Calc)"]
    STG --> QC{"Data Contracts Gate<br/>(Unique + FK + Bounds)"}
    QC -- "Pass" --> MART["Governed KPI Mart<br/>(mart_exec_dashboard)"]
    MART --> SEM["Gold Semantic Metric Spec<br/>+ Column Lineage DAG"]
    SEM --> EXEC["Executive Dashboard & SCQA Memo"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **هندسة تحليلات حتمية:** تحويلات SQL طبقية (`raw -> stg -> mart`) تحقق `Idempotency` التام عند إعادة التشغيل.
2. **عقود الجودة وحوكمة المؤشرات:** بوابة اختبارات آلية + توثيق `Gold Metric Spec` بمالك وحبيبة ومعادلة واحدة.
3. **تتبع المصدر والأثر (`Column Lineage`):** شجرة `DAG` تتيح تتبع كل رقم في اللوحة حتى عمود المصدر الخام وتقدير `Blast Radius`.
4. **التواصل والقرار التنفيذي:** مخرجات لوحة قياس واضحة + ملخص `BLUF` يقدم التوصية والأثر المالي وحدود الثقة.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية نظيفة وقابلة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وخطوات التطوير.
- [`starter/executive_dashboard_lineage.py`](starter/executive_dashboard_lineage.py) — منصة تحليلات تنفيذية متكاملة تجمع طبقات SQLite، عقود الجودة، طبقة المؤشرات الذهبية، تتبع مصدر البيانات (`Lineage`)، وملخص SCQA.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **هندسة المستودع والطبقات الحتمية** | 25% | نموذج `stg -> mart` نظيف بدون تكرار وتطابق `SHA-256` عند إعادة التشغيل |
| **عقود الجودة وتتبع المصدر (`Lineage`)** | 30% | اجتياز الاختبارات المرجعية وتتبع جميع الأعمدة الخام المغذية لكل KPI |
| **حوكمة المؤشرات وأطر القرار** | 25% | مواصفة `Gold` موثقة + ربط النتائج بقرار `RICE / EV` أو توصية صريحة |
| **جودة المذكرة التنفيذية والاختبارات** | 20% | وضوح السرد التنفيذي (`BLUF`) واجتياز جميع الاختبارات الآلية |

---

## 6. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار علم البيانات والتحليل (`Data Science & Analytics`)**! لمتابعة التعمق التخصصي وبناء النماذج التنبؤية:
- [**المسار 02 — تعلّم الآلة (`Machine Learning`)**](../../../02-machine-learning/README.md) — بناء وتقييم وضبط نماذج تعلّم الآلة الخاضعة للإشراف وغير الخاضعة للإشراف ومنع تسرب البيانات.
- [**توثيق الإنجاز في متتبع التقدم (`PROGRESS-TRACKER.md`)**](../../../../PROGRESS-TRACKER.md) — تحديث قائمة الإنجاز وإرفاق رابط المشروع في معرض الأعمال.

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المسار التالي: تعلّم الآلة ➡️](../../../02-machine-learning/README.md)
