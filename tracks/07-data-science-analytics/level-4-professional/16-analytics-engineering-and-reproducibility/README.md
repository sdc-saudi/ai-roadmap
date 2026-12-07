[⬅️ المحطة السابقة](../../level-3-advanced/15-data-quality-and-lineage/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-metrics-governance/README.md)

---

# المحطة 16 — `Analytics engineering and reproducibility` | هندسة التحليلات وقابلية التكرار

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-4-professional/16-analytics-engineering-and-reproducibility/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 15 — جودة البيانات وتتبع مصدرها](../../level-3-advanced/15-data-quality-and-lineage/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/analytics_dbt_style_pipeline.py`](examples/analytics_dbt_style_pipeline.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المحلل المتقدم يكتب استعلاماً ممتازاً لمرة واحدة؛ أما **مهندس التحليلات (`Analytics Engineer`)** فيبني نماذج بيانات طبقية مجرّبة وموثقة كأكواد برمجية (`Code-First Analytics`) لا تتكسر عند إعادة التشغيل.  
يعتمد أسلوب **`dbt` الحديث** على فصل المستودع إلى طبقات واضحة (**`raw → staging → intermediate → mart`**)، وضمان **عدم التكرار الحتمي (`Idempotency`)**، وتشغيل اختبارات آلية (`unique` و`not_null` و`relationships`) بعد كل بناء.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. هيكلة مستودع التحليلات في 3 طبقات نظيفة: **`Staging` (التنظيف وإزالة التكرار)**، **`Intermediate` (الدمج المنطقي)**، و**`Mart` (جداول المستهلك النهائي)**.
2. تحقيق **التكرار الحتمي (`Idempotency`)** بحيث ينتج إعادة تشغيل المسار مرتين النتيجة والبصمة نفسهما دون تضاعف صفوف.
3. كتابة **اختبارات مخطط وقواعد أعمال آلية** تتحقق من التفرد، العلاقات المرجعية، وعدم سالبية الإيراد الصافي.
4. فهم تدفق **النشر الهندسي (`Version Control + Modular SQL + Automated Tests`)** لبيانات الأعمال.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية الطبقات الثلاث بأسلوب dbt (`Modular SQL DAG`)

```mermaid
flowchart LR
    RAW["Raw Sources<br/>(raw_customers, raw_orders)"] --> STG["Staging Layer<br/>(stg_* : Trim, Cast, Deduplicate)"]
    STG --> INT["Intermediate Layer<br/>(int_* : Business Joins & Filters)"]
    INT --> MART["Mart Layer<br/>(mart_daily_revenue)"]
    MART --> TST["Automated Schema Tests<br/>(unique, not_null, relationships)"]
```

### مسؤوليات كل طبقة في هندسة التحليلات

| الطبقة | القاعدة الذهبية | ما يُسمح وما يُمنع فيها |
| :--- | :--- | :--- |
| **`Staging (stg_*)`** | علاقة `1:1` مع جداول المصدر الخام | تسمح بتوحيد الأسماء والأنواع وإزالة التكرار؛ **يُمنع** فيها استخدام `JOIN` أو التجميع |
| **`Intermediate (int_*)`** | تجميع المنطق المشترك وإثراء الجداول | تربط العملاء بالطلبات وتطبق فلاتر الأعمال المعيارية مثل `status='completed'` |
| **`Mart (mart_*)`** | جداول جاهزة مباشرة للوحات ذكاء الأعمال (`BI`) والتقارير | نماذج نجمية أو مجمّعة موثقة وعليها اختبارات صارمة |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| كتابة `INSERT INTO mart ...` دون حذف اللقطة أو دمج حتمي (`MERGE`) | تتضاعف أرقام اللوحة إذا شُغّلت المهمة (`Job`) مرتين بالخطأ! | تصميم نماذج **`Idempotent`** تعطي المخرج نفسه مهما تكرر التشغيل |
| كتابة منطق الإيراد الصافي (`gross - discount`) في 6 لوحات مختلفة | أي تغيير بسيط في قاعدة الخصم يكسر 6 لوحات | وضع القاعدة في `stg_orders` / `int_*` مرة واحدة لتغذي كل جداول `Marts` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [dbt Labs — Analytics Engineering Best Practices](https://docs.getdbt.com/best-practices) — الدليل القياسي لتقسيم نماذج التحليلات إلى staging وintermediate وmarts.
- [The Turing Way — Guide for Reproducible Research](https://book.the-turing-way.org/reproducible-research/reproducible-research) — مبادئ إعادة الإنتاج والاختبارات الحتمية والتحكم في الإصدارات للتحليلات.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *تطبيق مبادئ هندسة التحليلات وبناء طبقات النماذج المعيارية.*
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — *تصميم تحويلات SQL نظيفة وقابلة للاختبار والتوثيق.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت خط هندسة تحليلات في SQLite يمر عبر `raw -> stg -> int -> mart` مع إزالة تكرار عبر `ROW_NUMBER()`، ويشغّله مرتين لإثبات الحتمية (`Idempotency`) عبر `SHA-256` مع 4 اختبارات مخطط وأعمال آلية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/analytics_dbt_style_pipeline.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة جدول `mart_customer_summary` واختبار تغطية العملاء النشطين (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فصل التنظيف (`stg_*`) عن الربط (`int_*`) عن جداول الاستهلاك النهائي (`mart_*`).
- [ ] إثبات تطابق النتائج بعد تشغيل خط المعالجة مرتين (`Idempotent Pipeline`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/analytics_dbt_style_pipeline.py`](examples/analytics_dbt_style_pipeline.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-data-quality-and-lineage/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-metrics-governance/README.md)
