[الوحدة السابقة: NumPy وPandas](../08-numpy-and-pandas/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: تصوير البيانات](../10-data-visualization/README.md)

# قواعد البيانات العلائقية ولغة `SQL` (فرض المفاتيح الأجنبية ودوال النوافذ و`EXPLAIN QUERY PLAN`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/09-sql-and-databases/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | حسب الحاجة (`As Needed` — أساسية لمسار `07` ومهمة لمسارات `01` و`02` و`08`) — دفتر Colab تفاعلي (`Colab Notebook` عبر `sqlite3` المدمج) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` النموذج العلائقي و`PRAGMA foreign_keys` ومشهد قواعد البيانات في 2026 + `40 د` تطبيق `LEFT JOIN` و`CTEs` و`ROW_NUMBER()` و`EXPLAIN QUERY PLAN` + `35 د` تشخيص الأعطال وإكمال تحدي `# TODO` + `30 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_sql_checkpoint.py`](tests/test_sql_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في البيئات الإنتاجية لا تُخزَّن بيانات العملاء والطلبات والتسجيلات داخل ملفات CSV مسطّحة، بل داخل **قواعد بيانات علائقية** تحكمها قيود تكامل مرجعي (`Foreign Keys`) وفهارس (`Indexes`). كثير من أعطال البيانات وأمن المعلومات تنشأ من أربع هفوات متكررة: نسيان تفعيل `PRAGMA foreign_keys = ON;` في **SQLite** (فتُقبل سجلات يتيمة صمتاً)، أو دمج مدخلات المستخدم عبر `f-string` (مما يفتح ثغرة **SQL Injection**)، أو تضخيم الإيرادات والعدادات بسبب `JOIN Fan-out` دون تجميع مسبق، أو القسمة الصحيحة في SQLite (`1 / 2 == 0`) التي تمحو النسب المئوية صمتاً.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- إنشاء نموذج علائقي موحّد (`users` و`courses` و`enrollments`) مع فهارس صريحة وتعبئة الجداول بالبيانات الأولية (`Seeding`) عبر [`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) و[`notebook.ipynb`](notebook.ipynb) بنفس المخطط بالضبط.
- تفعيل **`PRAGMA foreign_keys = ON;`** في كل اتصال SQLite وإثبات رفض السجلات اليتيمة وقيود `CHECK` عبر استثناء **`sqlite3.IntegrityError`**.
- كتابة استعلامات تحليلية دقيقة باستخدام **`LEFT JOIN`** (لاكتشاف المتعلمين غير النشطين والدورات بلا إكمال)، و**`CTEs (WITH)`** مع دالة النافذة **`ROW_NUMBER() OVER (PARTITION BY ...)`**، وفحص استخدام الفهرس عبر **`EXPLAIN QUERY PLAN`**.
- حماية جميع الاستعلامات بعلامات الاستفهام المعلمية (`?`) واجتياز جميع اختبارات [`tests/test_sql_checkpoint.py`](tests/test_sql_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر محرك قاعدة البيانات بناءً على نمط القراءة والكتابة وحجم التحليلات وحاجة التطبيق للبحث الدلالي:

| نمط الاستخدام | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **النماذج الأولية والاختبارات والتخزين المحلي المدمج** | **`SQLite`** (مدمج في بايثون، صفر خوادم، مع إلزام **`PRAGMA foreign_keys = ON;`** ووضع `WAL` عند التزامن) | انتقل إلى **`PostgreSQL`** فور ظهور عدة خوادم تطبيق تكتب في آنٍ واحد عبر الشبكة | الاعتماد على SQLite دون تفعيل `PRAGMA foreign_keys = ON;` في كل اتصال جديد |
| **تطبيقات الإنتاج والذكاء الاصطناعي (`OLTP + Vectors`)** | **`PostgreSQL` + امتداد `pgvector`** (معاملات ACID + فهارس SQL + بحث متجهي `HNSW` في قاعدة واحدة) | أضف قاعدة متجهات مخصصة مثل **`Qdrant`** فقط عند تجاوز عشرات الملايين من المتجهات أو متطلبات تصفية فائقة | تشتيت البيانات بين قاعدتين منفصلتين في المراحل الأولى مما يعقّد المزامنة والصلاحيات |
| **التحليلات العمودية السريعة محلياً (`In-Process OLAP`)** | **`DuckDB`** (استعلامات SQL تحليلية مباشرة فوق `Parquet` و`CSV` و`PyArrow` و`Pandas`) | استخدم مخزناً سحابياً (`BigQuery` / `Snowflake`) فقط عند تجاوز بيانات الشركة عدة تيرابايت | تشغيل استعلامات تجميع ثقيلة فوق ملايين الصفوف على قاعدة الإنتاج التشغيلية مباشرة |
| **بناء الاستعلامات من بايثون** | **الاستعلامات المعلمية (`?` في `sqlite3` أو `%s` في `psycopg`)** | استخدم `SQLAlchemy` / `SQLModel` عند كبر عدد الجداول والحاجة لإدارة ترحيلات المخطط (`Alembic`) | دمج مدخلات المستخدم عبر `f"SELECT ... WHERE city = '{city}'"` إطلاقاً |

> **متى لا تستخدم `SQLite` أو قواعد البيانات العلائقية أصلاً؟**
> لا تستخدم `SQLite` كخلفية كتابة عالية التزامن لمجموعة خدمات مصغّرة (`Multiple Pods / Containers`) لأنها تعتمد على قفل ملف محلي واحد؛ استخدم `PostgreSQL` هناك. ولا تحشر ملفات ضخمة غير مهيكلة (مثل الصور وملفات PDF والتسجيلات الصوتية) داخل أعمدة `BLOB` في قاعدة البيانات؛ احفظها في تخزين كائني (`Object Storage` مثل S3/R2) وخزّن المسار والبيانات الوصفية فقط في الجدول العلائقي.

---

## المخطط العلائقي الموحّد وترتيب التنفيذ المنطقي

```mermaid
erDiagram
    USERS ||--o{ ENROLLMENTS : "enrolls"
    COURSES ||--o{ ENROLLMENTS : "contains"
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

### الترتيب المنطقي لتنفيذ استعلام SQL
رغم كتابة `SELECT` في السطر الأول، ينفّذ محرك قاعدة البيانات العبارات بهذا الترتيب المنطقي:

`FROM / JOIN` -> `WHERE` -> `GROUP BY` -> `HAVING` -> `SELECT` -> `WINDOW` -> `ORDER BY` -> `LIMIT`

لهذا السبب لا يمكن استخدام اسم مستعار (`Alias`) عُرّف داخل `SELECT` في شرط `WHERE`، كما أن حساب نسبة الإكمال المئوية يتطلب تحويل البسط إلى عدد عشري (`100.0`) وحماية المقام من الصفر عبر `NULLIF`:

$$\text{CompletionRate}_u = \text{COALESCE}\!\left(\frac{\sum_{i \in E_u} \text{completed}_i \times 100.0}{\text{NULLIF}(|E_u|,\; 0)},\; 0.0\right)$$

---

## أعطال `SQL` الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان `PRAGMA foreign_keys = ON;` في SQLite** | نجاح إدراج `user_id = 9999` غير موجود دون أي خطأ | SQLite يعطّل فحص المفاتيح الأجنبية افتراضياً للتوافق التاريخي | نفّذ `PRAGMA foreign_keys = ON;` داخل دالة الاتصال الموحدة وتحقّق أن قيمته `1` |
| **2. ثغرة حقن SQL (`SQL Injection`)** | تمرير `"Riyadh' OR '1'='1"` يسرّب كل سجلات الجدول | بناء الاستعلام عبر `f-string` أو `+` بدلاً من المعاملات | مرّر كل مدخل عبر `cursor.execute(sql, (param,))` دائماً |
| **3. تضخيم الصفوف (`JOIN Fan-out`)** | تضاعف إجمالي المبيعات أو عدد المستخدمين مرتين أو أكثر | دمج جدول رئيسي مع جدولين تفصيليين بعلاقة `1-to-Many` مباشرة | جمّع كل جدول تفصيلي داخل `CTE` مستقل قبل إجراء `JOIN` |
| **4. كسر `LEFT JOIN` بوضع شرط الجدول الأيمن في `WHERE`** | اختفاء الدورات ذات الصفر تسجيل مكتمل كأنها `INNER JOIN` | وضع `WHERE e.completed = 1` يستبعد صفوف `NULL` الناتجة عن `LEFT JOIN` | ضع الشرط داخل عبارة الربط `LEFT JOIN ... ON ... AND e.completed = 1` ثم افحص `WHERE e.enrollment_id IS NULL` |
| **5. القسمة الصحيحة في SQLite** | ظهور نسبة الإكمال `0` لمتعلم أكمل دورة من اثنتين (`1/2`) | قسمة `INTEGER / INTEGER` في SQLite تقطع الكسر | اضرب البسط في `100.0` واستخدم `NULLIF(COUNT(...), 0)` لتفادي القسمة على صفر |
| **6. المسح الكامل للجدول (`SCAN`) بدلاً من الفهرس** | بطء حاد للاستعلامات مع نمو الجداول | غياب فهرس (`Index`) على أعمدة التصفية والربط (`city` و`user_id`) | افحص الاستعلام عبر `EXPLAIN QUERY PLAN` وأضف الفهرس المناسب للتحول إلى `SEARCH ... USING INDEX` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لإنشاء قاعدة بيانات `SQLite` في الذاكرة بنفس المخطط الموحّد (`users` و`courses` و`enrollments`)، واختبار رفض السجل اليتيم عبر `PRAGMA foreign_keys = ON;`، وفحص خطة التنفيذ `EXPLAIN QUERY PLAN`، وإكمال تحدي الاستعلام غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/sdc_analytics_sql.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_sql_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **النموذج العلائقي و`PRAGMA foreign_keys` ومشهد 2026 (30 دقيقة):** فهم القيود المرجعية والفهارس، ومقارنة `SQLite` و`PostgreSQL + pgvector` و`DuckDB`.
2. **التطبيق التفاعلي للاستعلامات التحليلية (40 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وتجربة `LEFT JOIN` و`CTEs` و`ROW_NUMBER()` و`EXPLAIN QUERY PLAN`.
3. **تشخيص الأعطال وإكمال تحدي `# TODO` (35 دقيقة):** اختبار صدّ حقن `SQL Injection`، وملاحظة فخ القسمة الصحيحة، وكتابة استعلام معدل الإكمال في خلية `# TODO`.
4. **بوابة إثبات البناء (30 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_sql_checkpoint.py`](tests/test_sql_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [PostgreSQL Official Tutorial](https://www.postgresql.org/docs/current/tutorial.html) — الدليل الرسمي القياسي لقواعد البيانات العلائقية ولغة SQL الإنتاجية.
- [SQLite SQL Language Reference](https://www.sqlite.org/lang.html) — المرجع الرسمي لصياغة الاستعلامات و`CTEs` ودوال النوافذ في `SQLite`.
- [SQLite Foreign Key Support (`PRAGMA foreign_keys`)](https://www.sqlite.org/foreignkeys.html) — التوثيق الرسمي لسبب تعطيل المفاتيح الأجنبية افتراضياً وكيفية فرضها بأمان.
- [SQLite EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html) — كيفية قراءة خطط التنفيذ والتمييز بين المسح الكامل `SCAN` والبحث المفهرس `SEARCH USING INDEX`.
- [Python Standard Library — `sqlite3` Module](https://docs.python.org/3/library/sqlite3.html) — التوثيق الرسمي للاستعلامات المعلمية الآمنة وإدارة الاتصالات في بايثون.
- [SQLBolt — Interactive SQL Lessons](https://sqlbolt.com/) — تمارين تفاعلية مباشرة في المتصفح للتدرب على `JOIN` والتجميع.
- [pgvector — Open-Source Vector Similarity Search for PostgreSQL](https://github.com/pgvector/pgvector) — توثيق امتداد البحث المتجهي داخل `PostgreSQL` لتطبيقات الذكاء الاصطناعي.
- [DuckDB Documentation](https://duckdb.org/docs/stable/) — مرجع التحليلات العمودية السريعة (`In-Process OLAP`) بلغة SQL فوق ملفات البيانات المحلية.

### شروحات فيديو مختارة (YouTube)
- [د. محمد الدسوقي — Database 1 — سلسلة أساسيات قواعد البيانات الكاملة (40 محاضرة)](https://www.youtube.com/playlist?list=PL37D52B7714788190) *(عربي — تصميم قواعد البيانات العلائقية والجداول والاستعلامات بالعربية)*.
- [د. محمد الدسوقي — عملي أساسيات قواعد البيانات وأوامر SQL](https://www.youtube.com/watch?v=A54KSeCfHjM) *(عربي — تطبيق عملي على أوامر SQL الأساسية والربط بين الجداول)*.
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN — دورة شاملة للاستعلامات والتجميعات والربط في قواعد البيانات)*.

[الوحدة السابقة: NumPy وPandas](../08-numpy-and-pandas/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: تصوير البيانات](../10-data-visualization/README.md)
