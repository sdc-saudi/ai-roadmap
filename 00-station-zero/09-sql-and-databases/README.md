[⬅️ الوحدة السابقة](../08-numpy-and-pandas/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../10-data-visualization/README.md)

---

# الوحدة 09 — `SQL & databases` | قواعد البيانات ولغة SQL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/09-sql-and-databases/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | حسب الحاجة (`As Needed` — أساسية لمسار `07` ومهمة لمسارات `01`، `02`، `08`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook` عبر `sqlite3` المدمج) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) + [`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

قبل بناء نموذج تنبؤ أو لوحة مؤشرات، توجد البيانات الحقيقية غالباً داخل **قواعد بيانات علائقية** (`PostgreSQL`، `SQLite`، `BigQuery`) وليس ملفات CSV جاهزة.  
يمكّن إتقان استعلامات `SQL` النظيفة—وخاصة `JOIN`، و`GROUP BY`، و`CTEs (WITH)`، ودوال النوافذ `ROW_NUMBER()`—من استخراج البيانات بدقة من المصدر وتفادي أخطاء مضاعفة الصفوف أو ثغرات الحقن البرمجي (`SQL Injection`).

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. تصميم نموذج علائقي بسيط بمفاتيح أساسية وأجنبية (`Primary Key` / `Foreign Key`).
2. استخدام `INNER JOIN` و`LEFT JOIN` بدقة لاكتشاف السجلات المفقودة دون تضخيم الأرقام.
3. تنظيم الاستعلامات المعقدة عبر `CTEs` (`WITH`) واستخراج الترتيب الأعلى لكل مجموعة عبر `ROW_NUMBER() OVER (PARTITION BY ...)`.
4. تنفيذ الاستعلامات داخل Python بأمان باستخدام **الاستعلامات المعلمية (`Parameterized Queries`)** لمنع `SQL Injection`.

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) نموذج الجداول العلائقية في مثالنا

```mermaid
erDiagram
    USERS ||--o{ ENROLLMENTS : "enrolls"
    COURSES ||--o{ ENROLLMENTS : "has"
    USERS {
        int user_id PK
        text name
        text city
    }
    COURSES {
        int course_id PK
        text track
        text title
    }
    ENROLLMENTS {
        int enrollment_id PK
        int user_id FK
        int course_id FK
        int completed
        int score
    }
```

### ب) الترتيب المنطقي لتنفيذ استعلام SQL (مهم جداً!)
رغم أنك تكتب `SELECT` أولاً، فإن محرك قاعدة البيانات ينفّذ الاستعلام بهذا الترتيب:
`FROM / JOIN` ➔ `WHERE` ➔ `GROUP BY` ➔ `HAVING` ➔ `SELECT` ➔ `ORDER BY` ➔ `LIMIT`.
*ولهذا السبب لا تستطيع استخدام اسم مستعار (`Alias`) عرّفته في `SELECT` داخل شرط `WHERE`!*

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره على البيانات أو الأمن | الحل الصحيح |
| :--- | :--- | :--- |
| دمج جداول بعلاقة `1-to-Many` دون تجميع مسبق (`JOIN Fan-out`) | تتضاعف مبالغ المبيعات أو عدد المستخدمين وتنتج تقارير خاطئة | جمّع الجدول التفصيلي داخل CTE أولاً ثم اعمل `JOIN` |
| وضع متغير داخل الاستعلام عبر `f"SELECT ... {city}"` | ثغرة **SQL Injection** خطيرة! | استخدم علامات الاستفهام المعلمية `cursor.execute(sql, (city,))` |
| استخدام `INNER JOIN` عند البحث عن عناصر غير نشطة | تختفي كل الصفوف التي ليس لها مطابقة في الجدول الثاني! | استخدم `LEFT JOIN` مع شرط `WHERE right_table.id IS NULL` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [PostgreSQL Official Tutorial](https://www.postgresql.org/docs/current/tutorial.html) — الدليل الرسمي لأساسيات قواعد البيانات العلائقية واستعلامات SQL القياسية.
- [SQLite SQL Language Reference](https://www.sqlite.org/lang.html) — المرجع الرسمي لصياغة SQL والجداول والانضمام ودوال النوافذ في SQLite.

### ب) مصادر إضافية مختارة
- [SQLBolt — Interactive SQL Lessons](https://sqlbolt.com/) — تمارين تفاعلية مباشرة في المتصفح من الصفر حتى عمليات الدمج (Joins) والتجميع.
- [Mode SQL Tutorial (Intermediate & Window Functions)](https://www.thoughtspot.com/sql-tutorial) — شروحات تطبيقية ممتازة لاستعلامات `CTEs` ودوال النوافذ (`Window Functions`).



### ج) شروحات فيديو مختارة (YouTube)
- [د. محمد الدسوقي — Database 1 — سلسلة أساسيات قواعد البيانات الكاملة (40 محاضرة)](https://www.youtube.com/playlist?list=PL37D52B7714788190) *(عربي)* — *تصميم قواعد البيانات العلائقية والجداول والاستعلامات بالعربية.*
- [د. محمد الدسوقي — عملي أساسيات قواعد البيانات وأوامر SQL](https://www.youtube.com/watch?v=A54KSeCfHjM) *(عربي)* — *تطبيق عملي على أوامر SQL الأساسية والربط بين الجداول.*
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — *دورة شاملة للاستعلامات والتجميعات والانضمام في قواعد البيانات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

تستخدم هذه الوحدة قاعدة بيانات **SQLite في الذاكرة (`:memory:`)** مدمجة داخل Python دون الحاجة لأي خادم خارجي!  
شغّل الدفتر عبر **`Open in Colab`** أو نفّذ السكربت محلياً:

```bash
python3 examples/sdc_analytics_sql.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

اكتب 3 استعلامات تحليلية حقيقية (`Completion Rate`، `LEFT JOIN Inactive Users`، `Top-2 Courses via ROW_NUMBER`) في 25 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز الدقيق بين استخدام `INNER JOIN` و`LEFT JOIN`.
- [ ] كتابة استعلامات Python باستخدام `Parameterized Queries` (`?`) بدلاً من `f-strings`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../08-numpy-and-pandas/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../10-data-visualization/README.md)
