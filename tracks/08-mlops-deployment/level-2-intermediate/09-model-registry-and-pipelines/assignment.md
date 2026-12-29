# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | سجل النماذج وخطوط التشغيل (`Model Registry & Pipelines`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من سجل نماذج `MLflow 3.x` حديث يعتمد كلياً على الأسماء المستعارة (`@champion`، `@challenger`، `@rollback`) والوسوم غير القابلة للتبديل وتوقيع النموذج (`infer_signature`) فوق خلفية `SQLite` معزولة (`SQLAlchemy` + `Alembic`) دون أي استخدام لواجهات المراحل المهجورة (`transition_model_version_stage`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_registry_pipeline_checkpoint.py`](tests/test_registry_pipeline_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مخطط سجل النماذج في `SQLite` و`Alembic`** | وجود `registered_models` و`model_versions` و`registered_model_aliases` | الفحص عبر `sqlalchemy.inspect` و`MigrationContext` مع `0` ملفات `mlruns/` متسربة |
| **الإلغاء التام لواجهة المراحل المهجورة** | `0` استدعاءات لدالة `transition_model_version_stage` | التحقق من اعتماد الأسماء المستعارة `set_registered_model_alias` حصراً |
| **وسوم النسب وتوقيع `infer_signature`** | `git_sha` + `dataset_sha256` + `onnx_sha256` + تطابق الأعمدة | مطابقة بصمة `model.onnx` ورفض أي انحراف في أسماء أعمدة التوقيع |
| **بوابة التكافؤ العددي ومنع التراجع** | `parity_max_diff <= 1e-5` وحجب المرشح المتدهور `v3` | تمرير `v1` و`v2` ووسم `v3` بقيمة `gate_status=rejected` وحجب ترقيته باستثناء `PermissionError` |
| **حفظ `@rollback` والتراجع اللحظي** | حفظ `v1` في `@rollback` عند ترقية `v2` ثم استعادتها عند خرق `SLO` | التحقق من إعادة `@champion` إلى `v1` ووسم `v2` بقيمة `incident_status=rolled_back` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تدقيق بنية السجل الخلفية وإلغاء المراحل المهجورة (10 دقائق)
راجع دالتي `create_isolated_registry_client()` و`inspect_registry_backend()` في [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) وتحقق من جدول `registered_model_aliases` الذي تعتمد عليه `MLflow 3.x`.

### المهمة 2 — تتبع المراحل الخمس لخط الترقية والتراجع (10 دقائق)
شغّل [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) وتابع تسجيل `v1` و`v2` و`v3`، وحجب `v3` المتدهور دون المساس بالمؤشر `@champion`، ثم تفعيل `instant_alias_rollback()` لإعادة `v1`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`shadow_alias_and_repromotion_challenge`):
1. شغّل `run_automated_registry_pipeline()` داخل `tempfile.TemporaryDirectory()` للحصول على سجل تم تراجعه إلى `@champion=v1`.
2. درّب نسخة رابعة سليمة (`c_reg=2.0`) وسجّلها تحت `@challenger`، ومرّرها عبر `signature_and_skew_parity_gate()`، ثم عيّن لها أيضاً اسماً مستعاراً `@shadow` قبل ترقيتها إلى `@champion` وتأكيد حفظ `v1` في `@rollback`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/model_registry_pipeline.py
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_registry_pipeline_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 10

- [ ] استيعاب سبب استبدال مراحل السجل المهجورة بأسماء `MLflow 3.x` المستعارة (`@champion`، `@challenger`، `@rollback`) والوسوم غير القابلة للتبديل.
- [ ] التحقق من فرض توقيع `infer_signature` وبوابة التكافؤ العددي بين `scikit-learn` و`ONNX Runtime`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_registry_pipeline_checkpoint.py`](tests/test_registry_pipeline_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
