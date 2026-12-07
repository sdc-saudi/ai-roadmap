[⬅️ المحطة السابقة](../13-causal-reasoning-for-analytics/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-data-quality-and-lineage/README.md)

---

# المحطة 14 — `Advanced SQL and data modeling` | SQL المتقدمة ونمذجة البيانات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/14-advanced-sql-and-data-modeling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — التفكير السببي في التحليلات](../13-causal-reasoning-for-analytics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/star_schema_window_queries.py`](examples/star_schema_window_queries.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تصميم الجداول التحليلية بعقلية المعاملات التشغيلية (`3NF` المبعثر بعشرات الجداول) يبطئ الاستعلامات ويصعّب لوحات ذكاء الأعمال (`BI`).  
تحوّل **نمذجة البيانات النجمية (`Kimball Star Schema`)** المستودع إلى جداول حقائق (`Facts`) دقيقة الحبيبات وجداول أبعاد (`Dimensions`) واضحة، بينما تمكّن **دوال النوافذ في SQL (`Window Functions`: `RANK` و`SUM OVER` و`LAG`)** من إجراء حسابات الترتيب والتراكم والنمو دون اختناق `Self-Joins`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم **نموذج نجمي (`Star Schema`)** يفصل جداول الحقائق (`fact_order_lines`) عن جداول الأبعاد (`dim_customers` و`dim_products` و`dim_date`).
2. تحديد **الحبيبات (`Grain`)** بوضوح قبل كتابة أي استعلام تجميعي.
3. كتابة استعلامات **`CTEs` متعددة الطبقات** مع دوال النوافذ `RANK() OVER` و`SUM() OVER (ROWS BETWEEN ...)` لحساب القيمة الدائمة التراكمية (`LTV`).
4. حساب النمو الشهري المتسلسل (`MoM Growth`) داخل SQL مباشرة عبر دالة **`LAG() OVER`**.

---

## 3. الشرح المفاهيمي والتقني المركز

### مخطط النموذج النجمي (Kimball Star Schema)

```mermaid
erDiagram
    DIM_CUSTOMERS ||--o{ FACT_ORDER_LINES : "customer_sk"
    DIM_PRODUCTS ||--o{ FACT_ORDER_LINES : "product_sk"
    DIM_DATE ||--o{ FACT_ORDER_LINES : "date_key"
    DIM_CUSTOMERS {
        int customer_sk PK
        text customer_id
        text segment
        int is_current
    }
    DIM_PRODUCTS {
        int product_sk PK
        text product_name
        text category
    }
    DIM_DATE {
        text date_key PK
        text year_month
    }
    FACT_ORDER_LINES {
        int line_id PK
        int customer_sk FK
        int product_sk FK
        text date_key FK
        real net_revenue_sar
    }
```

### متى نستخدم `GROUP BY` مقابل `Window Functions`؟

| الميزة | `GROUP BY` | `Window Functions (OVER)` |
| :--- | :--- | :--- |
| **عدد الصفوف الناتجة** | يضغط الصفوف إلى صف واحد لكل مجموعة | يُبقي على تفصيل كل صف مع إضافة عمود محسوب |
| **الاستخدام المثالي** | إجمالي المبيعات لكل مدينة أو شهر | الترتيب ضمن الفئة (`RANK`)، والتراكم (`SUM OVER`)، والمقارنة بالشهر السابق (`LAG`) |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| خلط حبيبتين مختلفتين في جدول حقائق واحد (رأس الطلب + سطور الطلب) | تضاعف مبالغ الشحن أو الخصم عند التجميع | توحيد جدول الحقائق عند أدق حبيبة واحدة (`Line-Item Grain`) |
| إغفال `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` عند وجود تواريخ مكررة | يجمع SQLite قيم الأقران المتساوين بالتاريخ معاً افتراضياً (`RANGE`) | تحديد إطار النافذة صراحة بعبارة `ROWS BETWEEN` وترتيب حتمي مثل `(date_key, line_id)` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [SQLite Official Documentation — Window Functions](https://www.sqlite.org/windowfunctions.html) — المرجع الرسمي لصياغة دوال النوافذ وإطارات الصفوف (`ROWS` مقابل `RANGE`) في SQLite.
- [Kimball Group — Dimensional Modeling Techniques](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/) — المبادئ القياسية لتصميم جداول الحقائق والأبعاد ونظام SCD Type 2.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — *إتقان الاستعلامات المعقدة وتصميم النماذج التحليلية في SQL.*
- [د. محمد الدسوقي — عملي أساسيات قواعد البيانات وأوامر SQL](https://www.youtube.com/watch?v=A54KSeCfHjM) *(عربي)* — *تطبيقات عملية لهيكلة الجداول والربط العلائقي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت مخطط Star Schema في SQLite (`dim_customers` و`dim_products` و`dim_date` و`fact_order_lines`)، وينفّذ 3 استعلامات متقدمة بدوال النوافذ: ترتيب المنتجات الأعلى (`RANK`)، والتراكم للعميل (`SUM OVER`)، ونمو `MoM` عبر `LAG`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/star_schema_window_queries.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة نافذة المتوسط المتحرك لصفقتين وحساب الحصة من إجمالي الإيراد (`% Share`) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تصميم `Star Schema` بمفاتيح بديلة (`Surrogate Keys`) وحبيبة موحدة.
- [ ] التمكن من كتابة `RANK()` و`SUM() OVER` و`LAG()` في SQL القياسية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/star_schema_window_queries.py`](examples/star_schema_window_queries.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-causal-reasoning-for-analytics/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-data-quality-and-lineage/README.md)
