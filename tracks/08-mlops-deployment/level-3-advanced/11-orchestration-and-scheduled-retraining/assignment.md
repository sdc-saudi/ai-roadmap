# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التنسيق وإعادة التدريب المجدول (`Orchestration & Scheduled Retraining`)

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من محرك `DAG` متمحور حول الأصول (`DuckDB` -> `Pandera` -> `scikit-learn`/`ONNX` -> `MLflow 3.x` بأسماء مستعارة `@challenger`/`@champion`/`@rollback`) يطبّق إعادة التعبئة الحتمية (`Idempotent Backfill`) والمحاولات المحدودة عبر ساعة رتيبة محقونة (`VirtualClock`) والحجر الصحي للشرائح الفاسدة دون أي `time.sleep` أو واجهات مراحل مهجورة.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_retraining_dag_checkpoint.py`](tests/test_retraining_dag_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **نظافة المحرك والالتزام بواجهات `MLflow 3.x`** | `0` استدعاءات `transition_model_version_stage` و`0` `time.sleep` | فحص شيفرة [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) وعزل `mlflow.db` في `tmp_path` |
| **الترتيب الطوبولوجي وكشف الدورات** | رفض أي دورة أو اعتمادية مجهولة باستثناء `ValueError` | تنفيذ خوارزمية `Kahn` عبر `AssetDAGOrchestrator` |
| **محفزات إعادة التدريب ونافذة التجميد** | منع التحديث الدوري أثناء `freeze_window=True` وتفعيل طوارئ `PSI >= 0.25` | التحقق من `should_trigger_retraining()` في الحالات الثلاث |
| **التعافي بالمحاولات المحدودة وفحص `SLA`** | تعافي `2026-10-01` في المحاولة الثانية بتأخير أسي `100ms` وكشف خرق `SLA` | قياس `attempts` و`backoff_total_ms` و`duration_ms` عبر `VirtualClock` |
| **إعادة التعبئة الحتمية (`Idempotent Backfill`)** | `CACHED_IDEMPOTENT` عند إعادة تشغيل `2026-10-02` مع `0` إصدارات مكررة | التحقق من ثبات إجمالي الإصدارات المسجلة عند `3` (`v1` و`v2` و`v3` المرفوض) |
| **الحجر الصحي للشرائح الفاسدة وبوابة `F1`** | حجر `2026-10-03-poisoned` ورفض `2026-10-04-noisy` وبقاء `@champion == v2` | فحص جدول `quarantined_partitions` ووسم `gate_status=rejected` والتكافؤ العددي `<= 1e-5` |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — تدقيق سجل الشرائح والحجر الصحي في `DuckDB` (10 دقائق)
افحص دوال `init_warehouse_and_ledger()` و`AssetDAGOrchestrator.run_partition()` في [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) ولاحظ كيف يفرّق المحرك بين `TransientOrchestrationError` و`DataContractQuarantineError`.

### المهمة 2 — تشغيل الدورة الكاملة لخمس شرائح متتابعة (15 دقيقة)
نفّذ [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) وتتبع ترقية `v1` ثم `v2` (مع حفظ `v1` تحت `@rollback`)، وإعادة تشغيل `2026-10-02` الحتمية، وحجر `2026-10-03-poisoned`، ورفض `2026-10-04-noisy`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`backfill_window_and_quarantine_audit_challenge`):
1. أنشئ دالة تنفّذ إعادة تعبئة منظمة لقائمة مفاتيح شرائح (`partition_keys`) مع خيار `force_backfill`.
2. أرجع ملخصاً منظماً يضم عدد الشرائح المرقاة، عدد إصابات التخزين المؤقت الحتمي (`idempotent_hits`)، وقائمة الشرائح المحجورة في `quarantined_partitions` مع التأكد من سلامة `@champion`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/retraining_dag_orchestrator.py
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_retraining_dag_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 12

- [ ] استيعاب الفرق بين الأعطال العابرة (التي تعالج بالمحاولات المحدودة) ومخالفات عقد البيانات (التي تُحجر صحياً).
- [ ] التحقق من أن إعادة تشغيل نفس الشريحة لا تولّد إصدارات مكررة في `MLflow` ولا تعيد التدريب بلا داعٍ.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_retraining_dag_checkpoint.py`](tests/test_retraining_dag_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
