# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تتبع تجارب التعلم الآلي (`Experiment Tracking`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من نظام تتبع تجارب تعلّم آلة حقيقي باستخدام `MLflow` (`MlflowClient`) فوق خلفية `SQLite` معزولة (`SQLAlchemy` + `Alembic`) و`scikit-learn` (`SGDClassifier`) و`skl2onnx` و`onnxruntime` و`pandas` و`numpy` و`pydantic`: تسجيل المعاملات ومنحنيات الحقب (`step=epoch`) ووسوم النسب (`git_sha`، `dataset_sha256`، `uv_lock_sha256`)، وحفظ مخرجات آمنة (`model.onnx` و`model_signature.json` و`confusion_matrix.json`)، والاستعلام البرمجي لاختيار أفضل مرشح عبر `search_runs()`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_experiment_tracking_checkpoint.py`](tests/test_experiment_tracking_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مخطط `SQLite` و`SQLAlchemy` و`Alembic`** | وجود الجداول الأساسية ونسخة `Alembic` | التحقق عبر `sqlalchemy.inspect` و`MigrationContext` من جداول `MLflow` المعزولة في `tmp_path` |
| **تسجيل منحنيات الحقب (`step=epoch`)** | `12` خطوة مرتبة لخسارة التحقق و`F1` | استرجاع `get_metric_history()` لكل من `val_loss` و`val_f1` و`train_loss` |
| **وسوم النسب الثلاثة (`Provenance Tags`)** | `git_sha` + `dataset_sha256` + `uv_lock_sha256` | تخزين الوسوم التشفيرية في جدول `tags` لكل تشغيل مكتمل |
| **مخرجات آمنة بلا `pickle`** | `model.onnx` + `model_signature.json` + `confusion_matrix.json` | تنزيل المخرجات وتشغيل `model.onnx` في `onnxruntime` والتحقق من توقيع `infer_signature` |
| **الاستعلام البرمجي (`search_runs`)** | ترتيب تنازلي حسب `val_f1` مع دعم `max_val_loss` | إرجاع أعلى مرشح وتطبيق قيد الخسارة ورفع `LookupError` عند عدم مطابقة أي تشغيل |
| **العزل التام لمجلد العمل** | `0` مجلدات `mlruns/` أو `mlflow.db` في `cwd` | بقاء مجلد العمل نظيفاً تماماً عند تشغيل المسح داخل `tmp_path` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص جداول `SQLite` وترقية `Alembic` (10 دقائق)
راجع دالتي `create_isolated_mlflow_store()` و`inspect_sqlite_tracking_backend()` في [`examples/experiment_tracker.py`](examples/experiment_tracker.py) وتأكد من سبب استخدام `MlflowClient(tracking_uri=...)` مع `artifact_location` الصريح بدلاً من الحالة العالمية.

### المهمة 2 — تدقيق منحنى التعلّم ومخرجات `ONNX` و`Signature` (10 دقائق)
شغّل [`examples/experiment_tracker.py`](examples/experiment_tracker.py) ولاحظ كيف تتأثر خسارة التحقق و`val_f1` مع تغيّر معامل التنظيم `alpha` (خاصةً مقارنة `alpha=1e-2` مقابل الإفراط في التنظيم `alpha=5e-1`)، وكيف يُحفظ توقيع الإدخال/الإخراج `model_signature.json` بجانب `model.onnx`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`compare_regularization_curves_challenge`):
1. شغّل مسحاً معزولاً داخل `TemporaryDirectory` لتشغيلين: `alpha=1e-3` و`alpha=3e-1` لمدة `10` حقب.
2. استخرج عبر `client.get_metric_history()` قيمة `val_loss` في الحقبة الأولى والأخيرة لكل تشغيل، واستعلم عبر `select_best_candidate_run()` عن المرشح الفائز مع فرض `max_val_loss=0.50`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/experiment_tracker.py
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_experiment_tracking_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 07

- [ ] استيعاب بنية `MLflow` فوق `SQLite`/`SQLAlchemy`/`Alembic` وعزل مسار المخرجات عن جذر العمل.
- [ ] التحقق من تسجيل منحنيات الحقب ووسوم النسب (`git_sha`، `dataset_sha256`، `uv_lock_sha256`) وتوقيع `infer_signature`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_experiment_tracking_checkpoint.py`](tests/test_experiment_tracking_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
