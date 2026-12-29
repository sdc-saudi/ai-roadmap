[المحطة السابقة: المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الأمن وإدارة الأسرار والمفاتيح](../14-security-and-secrets-management/README.md)

# المحطة 13 — مدخل إلى مخازن الخصائص (`Feature Stores Overview`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/13-feature-stores-overview/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + مختبر مخزن خصائص مزدوج (`DuckDB ASOF JOIN` + `SQLite` مفهرس) |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` متى تحتاج مخزن خصائص ومتى يكون `DuckDB + Parquet` كافياً؟ مصفوفة القرار في أواخر 2026 + `45 د` الإثبات الكمي لتسرب المستقبل بالربط الساذج مقابل الربط الزمني الدقيق `DuckDB ASOF JOIN` + `45 د` بناء المخزن المتصل المفهرس في `SQLite` وحراس الصلاحية `TTL` وكشف انحراف التدريب عن الإنتاج `Parity Audit` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 12 — المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md) |
| **الحزم الفعلية** | `duckdb>=1.1`، `pandas>=2.2`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) · [`assignment.md`](assignment.md) · [`tests/test_feature_store_checkpoint.py`](tests/test_feature_store_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

يفشل عدد كبير من نماذج التعلّم الآلي عند الانتقال إلى الإنتاج ليس بسبب ضعف الخوارزمية بل بسبب خللين صامتين في طبقة الخصائص: **تسرب المستقبل (`Target / Time Leakage`)** عندما يربط دفتر التدريب أحداثاً قديمة بأحدث قيمة للخاصية في المستودع، و**انحراف التدريب عن الإنتاج (`Training-Serving Skew`)** عندما تختلف معادلة الحساب أو وحدة القياس أو حداثة البيانات بين خط التدريب غير المتصل وخدمة الاستدلال الحية.

يبني [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) **مختبر مخزن خصائص مزدوجاً (`DualFeatureStore`)** يجمع بين المحرك التحليلي **`DuckDB`** للتدريب التاريخي والمحرك العلائقي المفهرس **`SQLite`** للاستدلال منخفض الكمون:

1. **المخزن غير المتصل (`Offline Store` على `DuckDB`) والربط الزمني الدقيق (`ASOF LEFT JOIN`):** يحتفظ بسجل أحداث غير قابل للتعديل `offline_features(entity_id, feature_name, feature_value, event_ts)` ويولّد مجموعة التدريب باستعلام `ASOF LEFT JOIN` أصيل يضمن الشرط `label_ts >= event_ts`. ويثبت المختبر كمياً عبر `quantify_future_leakage()` أن الربط الساذج بأحدث قيمة يسرّب `66.7%` من صفوف العينة بمقدار تشويه متوسط يفوق `400` وحدة، بينما يحقق `ASOF JOIN` **صفر تسرب مستقبلي (`asof_leaky_rows == 0`)**.
2. **المخزن المتصل المفهرس (`Online Store` على `SQLite`) مع فحص `EXPLAIN QUERY PLAN`:** ينشئ فهرساً مركباً مخصصاً `CREATE INDEX idx_online_entity_feature_ts ON online_features(entity_id, feature_name, event_ts DESC)`، ويتحقق برمجياً عبر `EXPLAIN QUERY PLAN` من استخدام الفهرس مباشرةً دون مسح شامل للجدول (`SCAN`)، مع فرض حراس مدة الصلاحية **`TTL`** وإرجاع قيم افتراضية آمنة (`use_fallback_defaults=True`) مع إبقاء وسم `stale=True` للمراقبة.
3. **مدقق تكافؤ التدريب والتقديم (`Training-Serving Skew Parity Verifier`):** تقارن دالة `audit_training_serving_parity()` قيم `DuckDB ASOF JOIN` عند اللحظة `eval_ts` بالقيم الحية المخدّمة من `SQLite`، فتنجح عند التزامن (`max_abs_diff == 0.0`) وتلتقط فوراً أي خطأ تحويل وحدات أو قصور تحديث في المسار المتصل (`value_transform_skew` أو `missing_side`).

### مصفوفة القرار: متى لا تنشر مخزن خصائص؟ (`When NOT to Deploy a Feature Store` — أواخر 2026)

| المعيار التشغيلي | `DuckDB + Parquet` (بلا مخزن خصائص مستقل) | **`Feast`** (مفتوح المصدر) | **`Tecton`** (منصة مدارة مؤسسية) |
| :--- | :--- | :--- | :--- |
| **نمط الاستدلال** | دُفعي (`Batch`) أو شبه فوري (`Near-Real-Time`) | استدلال حي منخفض الكمون (`Redis`/`DynamoDB`) + تدريب تاريخي | استدلال حي فائق التزامن (`Streaming` + نوافذ زمنية لحظية `< 20ms`) |
| **حجم الفريق وعدد النماذج** | فريق صغير (`1–3` مهندسين، `1–3` نماذج) | فريق متوسط (`4–15` مهندساً، إعادة استخدام خصائص عبر عدة فرق) | مؤسسة كبرى بعشرات النماذج الحساسة للاحتيال والتوصيات الفورية |
| **التكلفة التشغيلية** | شبه صفرية (ملفات `Parquet` + `DuckDB` داخل خط `CI`/`Prefect`) | متوسطة (صيانة مستودع التعريفات + مهمة التموضع `Materialization` + `Redis`) | مرتفعة (اشتراك مدار + تكامل `Spark`/`Databricks`/`Snowflake` و`Kafka`) |
| **متى تختاره افتراضياً؟** | **الخيار الافتراضي الأول** حتى يثبت فعلياً وجود انحراف أو حاجة لقراءة حيّة `< 50ms` | عندما تتكرر نفس الخصائص عبر `3+` نماذج حية تحتاج `TTL` وربطاً زمنياً موحداً | عندما تتطلب الخصائص تجميعات تدفقية لحظية (`Streaming Aggregations`) بدعم `SLA` مؤسسي |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تنشر خادماً مستقلاً لمخزن خصائص (`Feast` مع `Redis` أو `Tecton`) إذا كانت جميع نماذجك تعمل بنمط الدفعات الليلية (`Batch Scoring`) أو تعتمد على خصائص تأتي كاملةً داخل حمولة طلب `API` نفسه (`Request-Time Features`). في هذه الحالة، إضافة مخزن متصل تضاعف نقاط الأعطال وتكلفة البنية دون أي فائدة، ويكفيك جدول `Parquet` تاريخي مع استعلام `DuckDB ASOF JOIN` داخل خط التدريب.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    EVT["Immutable Feature Events<br/>(entity_id, feature_name, value, event_ts)"] --> DUCK["Offline Store: DuckDB<br/>offline_features"]
    LBL["Training Labels<br/>(entity_id, label_ts, target)"] --> ASOF["DuckDB ASOF LEFT JOIN<br/>label_ts >= event_ts"]
    DUCK --> ASOF
    ASOF --> TRN["Leakage-Free Training Set<br/>(0 Future Leakage)"]
    DUCK -->|"materialize_to_online()"| SQLITE["Online Store: Indexed SQLite<br/>idx_online_entity_feature_ts"]
    SQLITE --> TTL["Online Lookup + TTL Guard<br/>Safe Fallback Defaults"]
    ASOF --> PAR["Parity Audit<br/>|offline - online| <= atol"]
    TTL --> PAR
```

### المعادلات الحاكمة للصحة الزمنية وصلاحية التخديم وتكافؤ المسارين

1. **تعريف الربط الزمني الدقيق (`Point-in-Time ASOF Semantics`):**
   لكل كيان $e$ وطابع تسمية $t_{\ell}$، تُختار قيمة الخاصية عند أحدث طابع حدث سابق أو مساوٍ للحظة التسمية فقط:

$$t^{*}(e, t_{\ell}) = \max\left\{\, t \in \mathcal{T}_e \;\middle|\; t \le t_{\ell} \,\right\}, \qquad x_{\text{ASOF}}(e, t_{\ell}) = x\!\left(e,\; t^{*}(e, t_{\ell})\right)$$

2. **معدل تسرب المستقبل في الربط الساذج (`Future Leakage Rate`):**
   يقيس نسبة الصفوف التي استعارت قيماً من المستقبل ($t_{\text{feat}} > t_{\ell}$)، ويجب أن يساوي صفراً دائماً في الربط الزمني الصحيح:

$$L_{\text{future}} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\!\left[\, t_{\text{feat}, i} > t_{\ell, i} \,\right], \qquad L_{\text{future}}^{\text{ASOF}} = 0$$

3. **حارس الصلاحية الزمنية وتكافؤ التدريب والتقديم (`TTL Guard` & `Training-Serving Parity`):**
   تُعدّ القيمة المتصلة متقادمة إذا تجاوز عمرها $\Delta t = t_{\text{now}} - t_{\text{event}}$ سقف الصلاحية $\text{TTL}$ أو انحرفت ساعتها إلى المستقبل ($\Delta t < 0$)، كما يُرفض أي انحراف عددي يتجاوز السماحية $\varepsilon$:

$$\text{stale} \iff \left(t_{\text{now}} - t_{\text{event}} > \text{TTL}\right) \lor \left(t_{\text{now}} - t_{\text{event}} < 0\right), \qquad \Delta_{\text{skew}} = \max_{(e, f)} \left|\, x_{\text{offline}}(e, f, t_{\text{eval}}) - x_{\text{online}}(e, f) \,\right| \le \varepsilon$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. دقة تدريب خيالية تنهار في الإنتاج (`Future Leakage`)** | `AUC = 0.98` في المختبر مقابل `0.64` بعد النشر | ربط التسميات التاريخية بجدول اللقطة الأحدث (`Latest Snapshot`) بدلاً من `ASOF JOIN` | إلزام خط التدريب باستعلام `DuckDB ASOF LEFT JOIN` والتحقق عبر `quantify_future_leakage()` |
| **2. انحراف تحويل الوحدات بين التدريب والاستدلال (`Transform Skew`)** | تحيّز حاد في درجات النموذج الحي دون أي تغيير في بيانات الدخل | حساب الخاصية بالريال في خط التدريب وبالدولار أو بصيغة مختلفة في خدمة الإنتاج | تشغيل `audit_training_serving_parity()` دورياً وتوحيد مصدر تحويل الخصائص |
| **3. بطء قراءة المخزن المتصل مع نمو عدد الكيانات** | قفزة زمن الاستدلال `p95` من `4ms` إلى `250ms` | غياب الفهرس المركب وقيام `SQLite` بمسح كامل للجدول (`SCAN`) | إنشاء `idx_online_entity_feature_ts` وتأكيده اختبارياً عبر `EXPLAIN QUERY PLAN` |
| **4. تقديم خصائص متقادمة بعد توقف وظيفة التموضع** | قرارات ائتمان أو تسعير مبنية على بيانات عمرها أيام | قراءة المخزن المتصل دون مقارنة `now_ts - event_ts` بسقف `ttl_seconds` | تفعيل حارس `TTL` وإرجاع قيمة افتراضية آمنة مع إبقاء `stale=True` لإطلاق تنبيه للمراقبة |
| **5. وصول أحداث متأخرة بترتيب غير زمني (`Out-of-Order Events`)** | استبدال قيمة حديثة بقيمة قديمة متأخرة أو تشويه جدول التدريب | كتابة الأحداث بالترتيب الوارد بدلاً من الفرز الزمني والربط على `event_ts` | الفرز الصريح حسب `(entity_id, event_ts)` داخل `ASOF JOIN` واستخدام `event_ts DESC` في المخزن المتصل |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) مختبر مخزن الخصائص المزدوج بالكامل داخل مسار مؤقت معزول: يستوعب سلسلة أحداث تاريخية في `DuckDB`، يثبت كمياً تسرب `66.7%` من الصفوف في الربط الساذج مقابل `0%` في `ASOF JOIN`، يتموضع إلى `SQLite` ويؤكد استخدام الفهرس `idx_online_entity_feature_ts` عبر `EXPLAIN QUERY PLAN`، يختبر حارس `TTL` والقيم الافتراضية الآمنة، ثم يدقق التكافؤ في حالتي التزامن وحقن انحراف التحويل.

```bash
# 1. تشغيل مختبر مخزن الخصائص المزدوج (DuckDB + Indexed SQLite) محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/sqlite_feature_store.py

# 2. تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_feature_store_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **مصفوفة القرار ومتى يكفي `DuckDB + Parquet` (25 دقيقة):** استيعاب كلفة البنية لمخازن الخصائص وتجنب الهندسة المفرطة المبكرة.
2. **الربط الزمني الدقيق وإثبات تسرب المستقبل في [`notebook.ipynb`](notebook.ipynb) (45 دقيقة):** مقارنة `ASOF LEFT JOIN` بالربط الساذج وفحص `quantify_future_leakage()`.
3. **المخزن المتصل المفهرس وفحص `EXPLAIN QUERY PLAN` وتكافؤ المسارين (45 دقيقة):** اختبار `idx_online_entity_feature_ts` وحراس `TTL` وكشف `value_transform_skew`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [DuckDB Official Docs — `FROM` Clause & `ASOF` Joins](https://duckdb.org/docs/stable/sql/query_syntax/from) — التوثيق الرسمي للربط الزمني الدقيق `ASOF LEFT JOIN` في `DuckDB`.
- [Feast Official Docs — Open-Source Feature Store](https://docs.feast.dev/) — المرجع القياسي لمعمارية المخزن المزدوج (غير المتصل والمتصل) المفتوح المصدر.
- [Feast Official Docs — Point-in-Time Joins Concept](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) — تأصيل صحة الزمن ومنع تسرب المستقبل أثناء بناء مجموعات التدريب.
- [SQLite Official Docs — Query Planning & Indexes](https://www.sqlite.org/queryplanner.html) — دليل تصميم الفهارس المركبة وقراءة مخرجات `EXPLAIN QUERY PLAN`.
- [Databricks Blog — What Is a Feature Store?](https://www.databricks.com/blog/what-is-a-feature-store) — شرح عملي لتوحيد الخصائص ومنع `Training-Serving Skew`.

### شروحات مرئية منتقاة (YouTube)
- [BugBytes — DuckDB and SQL for Data Analysis and Processing](https://www.youtube.com/watch?v=HJGiMTLcpDs) *(EN)* — تطبيق عملي لاستعلامات `DuckDB` التحليلية في بايثون.
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — أساسيات تصميم الجداول والاستعلامات والفهارس العلائقية.

[المحطة السابقة: المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الأمن وإدارة الأسرار والمفاتيح](../14-security-and-secrets-management/README.md)
