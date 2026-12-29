# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مدخل إلى مخازن الخصائص (`Feature Stores Overview`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من مخزن خصائص مزدوج (`DuckDB ASOF JOIN` للمسار غير المتصل + `SQLite` مفهرس بالفهرس `idx_online_entity_feature_ts` للمسار المتصل) يثبت كمياً منع تسرب المستقبل، ويفرض حراس `TTL` والقيم الافتراضية الآمنة، ويلتقط انحراف التدريب عن الإنتاج (`Training-Serving Skew`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_feature_store_checkpoint.py`](tests/test_feature_store_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صحة الربط الزمني `DuckDB ASOF JOIN`** | `asof_leaky_rows == 0` مقابل `naive_leaky_rows == 2` | الإثبات الكمي عبر `quantify_future_leakage()` أن `U-101` يرى `150.0` عند `t=300` لا `980.0` |
| **فهرسة المخزن المتصل والتحقق من خطة الاستعلام** | استخدام `idx_online_entity_feature_ts` وعدم وجود `SCAN` | فحص `PRAGMA index_list` ومخرجات `EXPLAIN QUERY PLAN` في `SQLite` |
| **حراس مدة الصلاحية `TTL` والقيم الافتراضية** | كشف التقادم وانحراف الساعة (`age < 0`) وتفعيل `used_fallback=True` | التحقق من `get_online_features()` في حالات الطزاجة والتقادم والكيان المفقود |
| **تدقيق تكافؤ التدريب والتقديم (`Parity Audit`)** | `passed == True` عند التزامن وكشف `value_transform_skew` و`missing_side` | مقارنة مخرجات `DuckDB ASOF` بقيم `SQLite` الحية عبر `audit_training_serving_parity()` |
| **معالجة الأحداث غير المرتبة زمنياً (`Out-of-Order`)** | جلب القيمة الصحيحة للأحداث الواردة بغير ترتيب زمني وإرجاع `NaN` قبل أول حدث | اختبار استيعاب أحداث غير مرتبة والتقطيع عند `up_to_ts` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مقارنة `ASOF LEFT JOIN` بالربط الساذج في `DuckDB` (10 دقائق)
افحص دالتي `build_point_in_time_training_set_asof()` و`quantify_future_leakage()` في [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) وتأمل حجم التشويه الرقمي الناتج عن الربط الساذج.

### المهمة 2 — تدقيق الفهرس المركب واختبار انحراف الوحدات (10 دقائق)
شغّل [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) وافحص مخرجات `EXPLAIN QUERY PLAN` وتقرير `Parity Skewed` بعد حقن تحويل وحدات خاطئ في المسار المتصل.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`batch_staleness_slo_and_parity_challenge`):
1. أنشئ مخزن `DualFeatureStore` داخل `tempfile.TemporaryDirectory()` وسجّل `3` كيانات وخاصيتين، ثم موضع القيم إلى المخزن المتصل.
2. نفّذ استعلاماً دُفعياً للكيانات الثلاثة عند زمن متأخر لحساب نسبة التقادم (`staleness_rate`)، واطبع تنبيهاً إذا تجاوزت `5%`، مع تشغيل `audit_training_serving_parity()` وتأكيد التطابق التام (`passed=True`).

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/sqlite_feature_store.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_feature_store_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 14

- [ ] استيعاب الفرق بين `DuckDB + Parquet` وبين نشر مخزن خصائص مستقل مثل `Feast` أو `Tecton`.
- [ ] التحقق من منع تسرب المستقبل عبر `ASOF LEFT JOIN` وضمان الفهرس المركب `idx_online_entity_feature_ts` في `SQLite`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_feature_store_checkpoint.py`](tests/test_feature_store_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
