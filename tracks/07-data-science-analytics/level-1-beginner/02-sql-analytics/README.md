[⬅️ المحطة السابقة](../01-data-questions-and-kpis/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-data-cleaning-and-profiling/README.md)

---

# المحطة 02 — `SQL analytics` | التحليل باستخدام SQL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/02-sql-analytics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — صياغة أسئلة البيانات ومؤشرات الأداء](../01-data-questions-and-kpis/README.md) · [وحدة SQL في محطة صفر](../../../../00-station-zero/09-sql-and-databases/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/sqlite_business_queries.py`](examples/sqlite_business_queries.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تقضي فرق التحليل معظم وقتها في استخراج الأرقام مباشرة من قواعد البيانات العلائقية قبل أي نمذجة أو تصور بياني.  
استعلام `SQL` سليم لا يقتصر على إرجاع جدول فحسب، بل يضمن دقة الحبيبات (`Grain`) عبر **تجنّب تضخيم الصفوف (`JOIN Fan-out`)**، واكتشاف العملاء غير النشطين عبر **`LEFT JOIN`**، وتطبيق شروط التجميع عبر **`HAVING`** و**`CASE WHEN`** مع الاستعلامات المعلمية الآمنة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تجميع الجداول التفصيلية (`order_items`) قبل الربط مع الجداول الرئيسية لمنع تضاعف الأرقام (`JOIN Fan-out`).
2. التفريق الدقيق بين `INNER JOIN` و`LEFT JOIN` لرصد العملاء بلا طلبات مكتملة.
3. استخدام `GROUP BY` مع `HAVING` و`CASE WHEN` لبناء تقارير شرائح المدن والإيراد الصافي.
4. تمرير الفلاتر بأسلوب معلمي (`Parameterized Queries`) لحماية الكود من ثغرات `SQL Injection`.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار تنفيذ استعلام SQL الآمن ومنع تضخيم الصفوف

```mermaid
flowchart LR
    OI["order_items + products<br/>(Line-Item Grain)"] --> CTE["CTE: order_totals<br/>GROUP BY order_id"]
    CTE --> J["JOIN orders + customers<br/>(Order Grain)"]
    J --> FLT["WHERE status = 'completed'"]
    FLT --> GRP["GROUP BY city + HAVING + CASE"]
```

### مقارنة أشكال الربط الأساسية

| نوع الربط | متى نستخدمه؟ | حالة اختبارية مهمة |
| :--- | :--- | :--- |
| `INNER JOIN` | عند تحليل الأحداث المكتملة فقط (الطلبات المرتبطة بعميل) | يستبعد العملاء الذين لم يطلبوا مطلقاً |
| `LEFT JOIN ... WHERE right.id IS NULL` | للعثور على السجلات المفقودة أو العملاء غير النشطين | يُظهر العميل رقم `4` (طلبه مسترجع) والعميل `6` (بلا طلبات) |
| `CTE Pre-Aggregation` | قبل ربط جدول رئيسي (`orders`) بجدول تفصيلي (`order_items`) | يمنع تكرار مبلغ الفاتورة بعدد البنود |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره على التقارير | الحل الصحيح |
| :--- | :--- | :--- |
| ربط جدول `orders` مع `order_items` وجمع حقل من جدول الطلب مباشرة | تتضاعف المبالغ بعدد الأصناف داخل الفاتورة! | تجميع جدول التفاصيل داخل `WITH order_totals AS (...)` أولاً |
| تصفية الجدول الأيمن داخل `WHERE` بعد `LEFT JOIN` دون `IS NULL` | يتحول استعلام `LEFT JOIN` فعلياً إلى `INNER JOIN` وتختفي الصفوف الفارغة | وضع شرط الحالة (`o.status = 'completed'`) داخل `ON` وليس في `WHERE` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [SQLite Official Documentation — Query Language](https://www.sqlite.org/lang.html) — المرجع الرسمي لصياغة الاستعلامات وCTEs والتعبيرات الشرطية في SQLite.
- [SQLBolt — Interactive SQL Lessons](https://sqlbolt.com/) — تمارين عملية تفاعلية لبناء Joins والتجميع والفرز بخطوات متدرجة.


### ج) شروحات فيديو مختارة (YouTube)
- [د. محمد الدسوقي — مقدمة قواعد البيانات وSQL Server](https://www.youtube.com/watch?v=-_wLgK0IKfo) *(عربي)* — *مدخل عربي لتعلّم قواعد البيانات وبناء الاستعلامات.*
- [د. محمد الدسوقي — عملي أساسيات قواعد البيانات وأوامر SQL](https://www.youtube.com/watch?v=A54KSeCfHjM) *(عربي)* — *تطبيق عملي على إنشاء الجداول واستعلامات SQL.*
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — *دورة SQL شاملة للربط والتجميع والتحليل العملي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينشئ المثال قاعدة بيانات SQLite في الذاكرة (`customers` و`products` و`orders` و`order_items`) وينفّذ 3 استعلامات تحليلية: حساب صافي إيراد المدن دون تضخيم `Fan-out`، ورصد غير النشطين عبر `LEFT JOIN`، والاستعلام المعلمي الآمن.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/sqlite_business_queries.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — استعلام مقارنة الفئات ومتوسط قيمة الطلب (`AOV`) حسب الشريحة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم الترتيب المنطقي لتنفيذ SQL (`FROM/JOIN -> WHERE -> GROUP BY -> HAVING -> SELECT -> ORDER BY`).
- [ ] استخدام CTEs لمنع تضخيم التجميع و`LEFT JOIN ... ON` لرصد السجلات غير النشطة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/sqlite_business_queries.py`](examples/sqlite_business_queries.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-data-questions-and-kpis/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-data-cleaning-and-profiling/README.md)
