[⬅️ المحطة السابقة](../19-stakeholder-communication/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-executive-analytics-dashboard-lineage/README.md)

---

# المحطة 20 — `End-to-end analytics product` | منتج تحليلي متكامل

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-4-professional/20-end-to-end-analytics-product/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق متكامل + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — التواصل مع أصحاب المصلحة](../19-stakeholder-communication/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/end_to_end_analytics_product.py`](examples/end_to_end_analytics_product.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في المرحلة النهائية من المسار، لا ننظر إلى SQL أو الإحصاء أو تتبع المصدر (`Lineage`) كجزر معزولة، بل ندمجها في **منتج تحليلي متكامل (`End-to-End Analytics Product`)** يعمل كبوابة موثوقة من البيانات الخام حتى طاولة القرار التنفيذي.  
يجمع هذا المنتج المتكامل بين: التنظيف الحتمي وعقود الجودة، مستودع الطبقات (`stg → mart`)، المؤشرات المحوكمة، تتبع الأثر والمصدر (`Lineage`)، ومذكرة القرار التنفيذية (`SCQA`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ربط جميع مراحل التحليل من الاستيعاب الخام حتى المذكرة التنفيذية في دورة برمجية واحدة متكاملة.
2. فرض **عقود الجودة (`Data Contracts`)** كبوابة آلية قبل إصدار أي رقم في جدول `mart_exec_kpis`.
3. تضمين **بيانات تتبع المصدر (`Lineage Metadata`)** ومواصفة المؤشر المعتمدة بجانب المخرجات الرقمية.
4. إنتاج ملخص تنفيذي آلي (`SCQA Brief`) يربط النتائج مباشرة بقرار عمل واضح.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية المنتج التحليلي المتكامل (End-to-End Architecture)

```mermaid
flowchart LR
    RAW["1. Raw Events"] --> STG["2. Staged Clean Layer<br/>(Deduplicate + Net Calc)"]
    STG --> QC{"3. Quality Contract Gate<br/>(Unique + Non-Neg)"}
    QC -- "Pass" --> MART["4. Governed KPI Mart<br/>+ Lineage Map"]
    MART --> SCQA["5. Executive SCQA Brief<br/>& Decision Recommendation"]
```

### بطاقة الجاهزية الإنتاجية للمنتج التحليلي

| المكوّن | الغرض التشغيلي | كيف يتم التحقق منه؟ |
| :--- | :--- | :--- |
| **طبقة الاستيعاب والتنظيف** | توحيد الصيغ وإزالة التكرارات | اختبار التفرد (`unique`) في `stg_clean_orders` |
| **طبقة المؤشرات (`Mart`)** | حساب الإيراد الصافي المعتمد | مطابقة صافي `Net MRR` (`gross - refund`) مع الميزانية |
| **مخطط المصدر (`Lineage`)** | ربط كل مؤشر بأصل أعمدته الخام | وجود خريطة اعتمادية موثقة لكل حقل في `mart_exec_kpis` |
| **السرد التنفيذي (`SCQA`)** | تسريع القرار دون إرهاق القارئ | جملة `BLUF` محددة الأثر والتوصية في السطر الأول |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تسليم استعلام SQL منفصل ومستند Word منفصل وصورة مخطط قديمة | تتفكك الصلة بين الرقم المطبوع ومصدره الحقيقي | توليد الأرقام والاختبارات وتتبع المصدر (`Lineage`) والملخص من مسار موحد قابل للتكرار |
| إغفال توثيق تتبع المصدر (`Lineage`) في المنتجات التحليلية السريعة | عند تغير جدول المصدر لا يعلم الفريق أي لوحات ستتعطل | حفظ قاموس `lineage_map` كجزء إلزامي من مخرجات المنتج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [dbt Labs — Production Analytics Engineering](https://docs.getdbt.com/best-practices) — بناء منتجات البيانات الموثوقة القابلة للاختبار والمراقبة في الإنتاج.
- [OpenLineage Specification](https://openlineage.io/) — توحيد بيانات تتبع المصدر ضمن خطوط البيانات والمنتجات التحليلية.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *منهجية بناء منتج تحليلي متكامل يخدم المؤسسة.*
- [Data Science بالعربي — كورس تحليل البيانات وشرح Power BI](https://www.youtube.com/watch?v=VycnrG3iweY) *(عربي)* — *دمج قواعد البيانات مع اللوحات والتقارير التنفيذية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدمج السكربت دورة التحليل الكاملة في خط SQLite واحد: استيعاب -> تنظيف وإزالة تكرار -> فحص عقد الجودة -> بناء جدول `mart_exec_kpis` -> إرفاق `Lineage` -> إصدار ملخص `SCQA` التنفيذي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/end_to_end_analytics_product.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة حساب نسبة التكرار (`Repeat Rate`) واختبار الحراسة قبل إصدار الملخص (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم تكامل جميع المحطات السابقة من `01` إلى `19` داخل منتج تحليلي واحد.
- [ ] ضمان عدم خروج أي تقرير تنفيذي قبل اجتياز عقود الجودة وتوثيق مسار البيانات (`Lineage`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/end_to_end_analytics_product.py`](examples/end_to_end_analytics_product.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../19-stakeholder-communication/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-executive-analytics-dashboard-lineage/README.md)
