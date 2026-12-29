[المشروع السابق: نشر آلي للنموذج عبر CI/CD](../../level-2-intermediate/project-cicd-model-deployment/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md)

# المحطة 11 — التنسيق وإعادة التدريب المجدول (`Orchestration & Scheduled Retraining`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/11-orchestration-and-scheduled-retraining/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + محرك `DAG` متمحور حول الأصول (`DuckDB` + `Pandera` + `ONNX` + `MLflow 3.x`) |
| **الوقت الواقعي** | **165 دقيقة** (`30 د` التحول من المهام العمياء إلى التنسيق المتمحور حول الأصول بين `Prefect 3` و`Dagster` و`Airflow` + `45 د` الاستيعاب المجزأ عبر `DuckDB` وعقد `Pandera` والحجر الصحي للشرائح الفاسدة + `50 د` التدريب الفعلي وتصدير `ONNX` وتسجيل `@challenger` وترقية `@champion` مع إعادة تعبئة حتمية `Idempotent Backfill` + `40 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط — نشر آلي للنموذج عبر CI/CD](../../level-2-intermediate/project-cicd-model-deployment/README.md) |
| **الحزم الفعلية** | `duckdb>=1.1`، `pandera>=0.22`، `scikit-learn>=1.6`، `mlflow-skinny>=2.18`، `sqlalchemy>=2.0`، `alembic>=1.13`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `pandas>=2.2`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) · [`assignment.md`](assignment.md) · [`tests/test_retraining_dag_checkpoint.py`](tests/test_retraining_dag_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

جدولة مهمة `Cron` عمياء تعيد تدريب النموذج كل أسبوع وتنشره تلقائياً هي أسرع طريق لتخريب نموذج إنتاجي مستقر؛ لأن شريحة بيانات تالفة (`Poisoned Partition`)، أو إعادة تشغيل مكررة لنفس اليوم (`Non-Idempotent Replay`)، أو فشل اتصال مؤقت بالمستودع دون حدود إعادة محاولة سيؤدي إما إلى تلويث سجل النماذج بإصدارات مكررة أو إلى استبدال `@champion` بنموذج فاسد.

يبني [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) **محرك تنسيق متمحوراً حول الأصول (`Asset-Centric Retraining DAG Engine`)** يطابق مباشرةً معماريتي **`Prefect 3`** (`@flow`/`@task` مع `retries` و`cache_key_fn`) و**`Dagster`** (`@asset` مع مفاتيح الشرائح الزمنية `PartitionsDefinition` وسجل التحقق `AssetCheck`) عبر خمسة أصول حقيقية متسلسلة:

1. **الاستيعاب المجزأ من `DuckDB` (`ingest_partition_duckdb`):** قراءة شريحة زمنية محددة (`partition_key`) من مستودع `warehouse.duckdb` وحساب بصمة البيانات `dataset_sha256` مع تعافٍ تلقائي من الأعطال العابرة عبر **محاولات محدودة بتأخير أسي (`Bounded Exponential Retries`)** وساعة رتيبة محقونة (`VirtualClock`) دون أي `time.sleep`.
2. **التحقق التعاقدي عبر `Pandera` والحجر الصحي (`validate_contract_pandera`):** فحص حدود الأعمدة والقيم الفارغة والتسميات بعقد `DataFrameSchema(strict=True, lazy=True)`. عند فساد الشريحة، تُسجّل في جدول `quarantined_partitions` داخل `DuckDB` وتُتخطى المهام اللاحقة (`SKIPPED`) فيبقى المؤشر `@champion` سليماً بالكامل.
3. **التدريب الحقيقي وتصدير `ONNX` (`train_and_export_onnx`):** تدريب خط `StandardScaler + LogisticRegression` على الشريحة المعتمدة، تقييم `F1` على العينة الذهبية، التصدير عبر `skl2onnx`، والتحقق من التكافؤ العددي أمام `onnxruntime` (`parity_max_diff <= 1e-5`).
4. **التسجيل المعزول في `MLflow 3.x` (`log_and_register_challenger_mlflow`):** تسجيل المعاملات والمقاييس وتوقيع `infer_signature` في قاعدة `SQLite` معزولة (`SQLAlchemy` + `Alembic`)، وربط الإصدار الجديد بالاسم المستعار **`@challenger`** عبر `set_registered_model_alias` دون أي استدعاء لواجهة المراحل المهجورة.
5. **بوابة الترقية وحفظ `@rollback` مع إعادة التعبئة الحتمية (`evaluate_and_promote_champion` + `partition_materializations`):** لا يُرقّى `@challenger` إلى `@champion` إلا إذا اجتاز عتبة `F1` وتفوّق على `@champion` الحالي مع حفظ السابق تحت `@rollback`. وعند إعادة تشغيل نفس `partition_key`، يقرأ المحرك سجل `partition_materializations` فيعيد `CACHED_IDEMPOTENT` دون كتابة أي إصدار مكرر.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **محرك التنسيق (`Orchestrator`)** | **`Prefect 3`** (لخطوط بايثون سريعة التبني ومرنة) أو **`Dagster`** (للفرق التي تحتاج نسب أصول وشرائح تاريخية قوية) | **`Apache Airflow 3`** فقط عندما تملك المنظمة عنقود `Airflow` مداراً وخبرات قائمة عليه | تشغيل سكربتات `cron` معزولة على خادم واحد بلا تتبع حالات أو إعادة محاولة أو سجل شرائح |
| **إعادة التعبئة الحتمية (`Idempotent Backfill`)** | تقييد كل تشغيل بمفتاح شريحة `(partition_key, asset_name)` وتخزين حالة التموضع في جدول سجل | مفاتيح تخزين مؤقت مبنية على `(partition_key + code_hash)` عند تغيير منطق المعالجة | كتابة `APPEND` عمياء تكرر الصفوف أو تسجّل إصدارات `MLflow` متطابقة عند كل إعادة تشغيل |
| **محفزات إعادة التدريب (`Retraining Triggers`)** | محفز مركب: حداثة البيانات + حجم العينات الموسومة + طوارئ الانحراف (`PSI`) مع احترام نافذة التجميد (`Freeze Window`) | إعادة تدريب مجدول أسبوعياً للبيانات شديدة الموسمية مع بوابة جودة صارمة قبل الترقية | إعادة التدريب اليومي الأعمى مع ترقية تلقائية بلا مقارنة أمام `@champion` |
| **عزل الأعطال والبيانات الفاسدة** | فصل الأخطاء العابرة (`Transient` -> إعادة محاولة محدودة) عن أخطاء العقد (`Contract` -> حجر صحي فوري `Quarantine`) | توجيه الشرائح المحجورة إلى طابور مراجعة (`Dead-Letter Partition`) مع تنبيه فريق البيانات | إعادة محاولة خطأ مخطط `Pandera` عشر مرات أو إيقاف خط التقديم الحي بسبب شريحة فاسدة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ منظومة تنسيق متعددة العقد مع جدول شرائح وإعادة تعبئة آلية إذا كان لديك نموذج واحد يُعاد تدريبه يدوياً مرة كل ربع سنة على مجموعة بيانات صغيرة ثابتة؛ فمهمة `GitHub Actions` مجدولة مع اختبار `pytest` وبوابة ترقية في `MLflow` تكفي تماماً وتقلل التعقيد التشغيلي. لا تنتقل إلى `Prefect` أو `Dagster` إلا عندما تتعدد الشرائح الزمنية أو تتشابك الاعتماديات بين خطوط البيانات والتدريب والتقييم.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    TRIG["Retraining Trigger<br/>Freshness / Volume / PSI<br/>+ Freeze Window Guard"] --> ING["1. ingest_partition_duckdb<br/>DuckDB Partition + Bounded Retries"]
    ING --> VAL{"2. validate_contract_pandera<br/>Strict Pandera Schema"}
    VAL -- "Corrupt Partition" --> QRN["Quarantine Table in DuckDB<br/>Downstream SKIPPED<br/>@champion Untouched"]
    VAL -- "Valid" --> TRN["3. train_and_export_onnx<br/>sklearn -> skl2onnx -> ORT Parity"]
    TRN --> REG["4. log_and_register_challenger_mlflow<br/>Isolated SQLite MLflow + @challenger"]
    REG --> GATE{"5. evaluate_and_promote_champion<br/>F1 >= min & >= @champion & Parity <= 1e-5"}
    GATE -- "Pass" --> PROMO["@champion -> @rollback<br/>@challenger -> @champion"]
    GATE -- "Regress" --> REJ["Tag gate_status=rejected<br/>@champion Preserved"]
```

### المعادلات الحاكمة للتأخير الأسي ومحفز إعادة التدريب وبوابة الترقية

1. **زمن التأخير الأسي المحدود للمحاولات العابرة (`Bounded Exponential Backoff`):**
   عند وقوع عطل عابر في المحاولة $k \in \{1, \dots, R_{\max}\}$ بزمن أساس $b_0$، يتضاعف زمن الانتظار على الساعة الرتيبة دون تجاوز سقف المحاولات $R_{\max}$:

$$d_k = b_0 \cdot 2^{k - 1}, \qquad D_{\text{total}} = \sum_{k=1}^{r} b_0 \cdot 2^{k - 1} = b_0 \left(2^{r} - 1\right)$$

2. **دالة محفز إعادة التدريب مع حماية نافذة التجميد (`Freeze-Aware Retraining Predicate`):**
   يُفعّل الخط عند تحقق طوارئ الانحراف (`PSI`) حتى داخل نافذة التجميد $F \in \{0, 1\}$، بينما تتطلب محفزات الجدولة أو حجم البيانات أن تكون نافذة التجميد مغلقة ($F = 0$):

$$\text{Trigger} = \mathbb{I}\!\left[\text{PSI} \ge \tau_{\text{psi}}\right] \lor \Bigl(\neg F \land \bigl((h \ge H_{\max} \land n \ge n_{\min}) \lor (n \ge N_{\text{vol}})\bigr)\Bigr)$$

3. **بوابة ترقية `@challenger` إلى `@champion` (`Promotion Gate`):**
   لا يتغير المؤشر الحي `@champion` إلا بتحقق شرطي الجودة والتكافؤ العددي معاً:

$$\text{Promote} \iff \left(F_1^{\text{cand}} \ge \max\!\left(F_{1,\min},\; F_1^{\text{champ}}\right)\right) \land \left(\Delta_{\text{ONNX}} \le 10^{-5}\right)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تكرار تسجيل النماذج عند إعادة التشغيل** | ظهور إصدارات `v2` و`v3` و`v4` متطابقة لنفس اليوم في سجل `MLflow` | غياب مفتاح الحتمية `(partition_key, asset_name)` في سجل التنفيذ | التحقق من `partition_materializations` وإرجاع `CACHED_IDEMPOTENT` ما لم يُطلب `force_backfill=True` |
| **2. تدمير `@champion` بسبب شريحة بيانات فاسدة** | هبوط حاد في دقة الإنتاج بعد مهمة إعادة تدريب ليلية | تمرير قيم سالبة أو `NaN` من مستودع البيانات مباشرةً إلى `fit()` | فرض `validate_contract_pandera` وحجر الشريحة الفاسدة في `quarantined_partitions` مع تخطي التدريب |
| **3. استنزاف المستودع بسبب إعادة المحاولة اللانهائية** | ارتفاع فواتير الحوسبة وتعليق الطابور لساعات | إعادة محاولة أخطاء المخطط الدائمة أو غياب `max_retries` وتأخير أسي | التفريق الصريح بين `TransientOrchestrationError` (محدود المحاولات) و`DataContractQuarantineError` (حجر فوري) |
| **4. تجاهل نافذة التجميد أثناء ذروة المبيعات** | انطلاق إعادة تدريب ثقيل أثناء موسم العروض وإبطاء قاعدة البيانات | محفز `Cron` جامد لا يراعي `freeze_window` ولا يفرّق بين التحديث الدوري والطوارئ | تمرير `freeze_window=True` لمنع التحديث الدوري مع السماح فقط بطوارئ `PSI >= 0.25` |
| **5. اختبارات تنسيق بطيئة وهشة بسبب `time.sleep`** | استغراق حزمة الاختبارات دقائق وتعثرها عشوائياً في `CI` | ربط منطق التأخير واتفاقية `SLA` بالوقت الحقيقي للجهاز | حقن ساعة رتيبة حتمية (`VirtualClock`) تتحقق من التأخير الأسي وخرق `SLA` في أجزاء من الثانية |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) دورة إعادة تدريب كاملة على خمس شرائح متتالية داخل مسار مؤقت معزول: تعافي الشريحة الأولى `2026-10-01` من عطل عابر وترقية `v1`، ترقية الشريحة المحسّنة `2026-10-02` إلى `v2` مع حفظ `v1` في `@rollback`، إعادة تشغيل حتمية لشريحة `2026-10-02` بصفر إصدارات مكررة، حجر الشريحة الفاسدة `2026-10-03-poisoned` عبر `Pandera`، وحجب الشريحة المشوشة `2026-10-04-noisy` عند بوابة `F1`.

```bash
# 1. تشغيل محرك تنسيق الأصول وإعادة التدريب محلياً في مسار معزول
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/retraining_dag_orchestrator.py

# 2. تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_retraining_dag_checkpoint.py
```

### توزيع الوقت المقترح (165 دقيقة)

1. **معمارية التنسيق المتمحور حول الأصول (30 دقيقة):** مقارنة `Prefect 3` و`Dagster` و`Airflow` وفهم مفاتيح الشرائح الزمنية.
2. **الاستيعاب من `DuckDB` وعقد `Pandera` والحجر الصحي (45 دقيقة):** تنفيذ استعلامات الشرائح ومراقبة حجر الشريحة الفاسدة في [`notebook.ipynb`](notebook.ipynb).
3. **التدريب وتصدير `ONNX` والترقية الحتمية في `MLflow 3.x` (50 دقيقة):** اختبار إعادة التعبئة الحتمية (`Idempotent Backfill`) ومحاكاة `VirtualClock` وخرق `SLA`.
4. **واجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Prefect 3 Official Docs — Getting Started](https://www.prefect.io/docs/v3/get-started) — الدليل الرسمي لبناء خطوط تنسيق بايثون مع المحاولات والتخزين المؤقت.
- [Prefect 3 Official Docs — Flows & Retries Concepts](https://www.prefect.io/docs/v3/concepts/flows) — تصميم التدفقات والمهام وسياسات التعافي من الأعطال العابرة.
- [Dagster Official Docs — Software-Defined Assets](https://dagster.io/docs/guides/build/assets) — المرجع القياسي للتنسيق المتمحور حول الأصول والشرائح الزمنية وإعادة التعبئة الحتمية.
- [Apache Airflow Docs — Core Concepts & DAGs](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html) — فهم الرسوم البيانية الموجهة والترتيب الطوبولوجي وجدولة المهام.
- [DuckDB Official Docs — SQL `SELECT` & Analytical Queries](https://duckdb.org/docs/stable/sql/statements/select) — استعلام الشرائح الجدولية محلياً داخل خط التدريب بأداء عالٍ.
- [Pandera Official Docs — DataFrame Schemas](https://pandera.readthedocs.io/en/stable/dataframe_schemas.html) — فرض عقود البيانات الإحصائية والهيكلية قبل التدريب.
- [MLflow Official Docs — ML Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — ترقية المرشحين عبر `@challenger` و`@champion` و`@rollback` في `MLflow 3.x`.

### شروحات مرئية منتقاة (YouTube)
- [Prefect — PAL 101: Prefect Basics (Write Workflows You Can Schedule and Monitor)](https://www.youtube.com/watch?v=sZaHczwu74k) *(EN)* — بناء وجدولة ومراقبة خطوط التنسيق بلغة بايثون.
- [Dagster — Dagster Data Orchestration 10 min Walkthrough](https://www.youtube.com/watch?v=L5kTxCM-tOk) *(EN)* — عرض عملي للتنسيق المتمحور حول الأصول والشرائح الزمنية.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — جدولة خطوط إعادة التدريب وتنسيق المهام الإنتاجية.

[المشروع السابق: نشر آلي للنموذج عبر CI/CD](../../level-2-intermediate/project-cicd-model-deployment/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md)
