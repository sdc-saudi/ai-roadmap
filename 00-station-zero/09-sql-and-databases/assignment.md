# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | قواعد البيانات العلائقية ولغة `SQL`

> **المدة المقترحة:** 30 دقيقة · **المجموعة:** حسب الحاجة (`As Needed`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتشغيل المخطط العلائقي الموحّد (`users` و`courses` و`enrollments`) مع فرض `PRAGMA foreign_keys = ON;`، وكتابة استعلامات `LEFT JOIN` و`CTEs` و`ROW_NUMBER()` واستعلامات معلمية آمنة ضد `SQL Injection`، واجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_sql_checkpoint.py`](tests/test_sql_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **فرض المفاتيح الأجنبية (`PRAGMA foreign_keys = ON`)** | `IntegrityError` إلزامي | تفعيل `PRAGMA foreign_keys == 1` ورفض أي إدراج لرقم `user_id` أو `course_id` غير موجود، ورفض قيم `completed`/`score` المخالفة لقيود `CHECK` |
| **دقة `LEFT JOIN` المضاد (`Anti-Join`)** | `Lama` + `Feature Engineering` | اكتشاف المتعلم غير النشط (`Lama`) واكتشاف الدورة بلا تسجيل مكتمل (`course_id == 22`) دون حذف الصفوف الصفرية |
| **دوال النوافذ (`ROW_NUMBER`) مع `CTEs`** | أعلى دورتين لكل مسار | ترتيب الدورات بدقة داخل كل مسار (`AI Engineering` و`Machine Learning`) عبر `PARTITION BY track` |
| **دقة حساب معدل الإكمال المئوي** | `50.0%` و`0.0%` بلا قطع صحيح | استخدام `100.0` و`NULLIF`/`COALESCE` بحيث يحصل `Sara` على `50.0%` ويحصل `Lama` غير النشط على `0.0%` |
| **مناعة الاستعلامات المعلمية واستخدام الفهرس** | `[]` ضد الحقن + `USING INDEX` | عودة قائمة فارغة أمام `"Riyadh' OR '1'='1"` وبقاء جدول `users` سليماً، وظهور `idx_users_city` في `EXPLAIN QUERY PLAN` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة المخطط الموحّد وفرض `PRAGMA foreign_keys = ON;` (8 دقائق)
افحص [`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) وتحقق من:
1. كيف تفتح `connect_sqlite()` الاتصال وتنفّذ `PRAGMA foreign_keys = ON;` وتتحقق من تفعيله قبل تسليم الاتصال.
2. كيف يُوحَّد المخطط العلائقي (`users` و`courses` و`enrollments`) مع قيود `FOREIGN KEY ... ON DELETE RESTRICT` و`CHECK` وفهارس `idx_users_city` و`idx_enrollments_user` و`idx_enrollments_course`.
3. كيف يضع استعلام `get_courses_without_completions()` شرط `AND e.completed = 1` داخل جملة `LEFT JOIN` وليس في `WHERE`.

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) لاستعلام معدل الإكمال (14 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول — الاستعلام 1)** وأكمل دالة `query_learner_completion_rates(conn: sqlite3.Connection)`:
1. اكتب استعلام SQL على جدولي `users u` و`enrollments e` باستخدام `LEFT JOIN` بحيث يظهر جميع المتعلمين الخمسة (بمن فيهم `Lama` غير النشط).
2. احسب `total_enrollments` و`completed_count` و`completion_rate_pct` باستخدام `SUM(e.completed) * 100.0 / NULLIF(COUNT(e.enrollment_id), 0)` داخل `COALESCE(..., 0.0)` وتقريب `ROUND(..., 1)`.
3. تأكد من اختفاء رسالة `[Learner TODO Pending]` وتحقق أن نتيجة `Sara` تساوي `50.0` ونتيجة `Lama` تساوي `0.0`.

### المهمة 3 — تشغيل السكربت وبوابة `pytest` الآلية (8 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/sdc_analytics_sql.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_sql_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `10`

- [ ] التحقق من تطابق أسماء الجداول (`users` و`courses` و`enrollments`) بين الدفتر والسكربت والاختبارات.
- [ ] إثبات أن تفعيل `PRAGMA foreign_keys = ON;` يرفع `sqlite3.IntegrityError` عند محاولة إدراج سجل يتيم.
- [ ] التحقق من كتابة كل استعلام يستقبل مدخلات عبر علامات الاستفهام المعلمية (`?`) وليس `f-string`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_sql_checkpoint.py`](tests/test_sql_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
