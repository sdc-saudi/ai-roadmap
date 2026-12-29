[المحطة السابقة: التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات النشر السحابي](../10-cloud-deployment-basics/README.md)

# المحطة 09 — سجل النماذج وخطوط التشغيل (`Model Registry & Pipelines`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/09-model-registry-and-pipelines/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` لماذا أُلغيت مراحل سجل النماذج القديمة لصالح الأسماء المستعارة والوسوم غير القابلة للتعديل في `MLflow 3.x` + `40 د` تدريب وتصدير `ONNX` وتسجيل الإصدارات مع توقيع `infer_signature` عبر `MlflowClient` + `35 د` بناء خط الترقية المؤتمت وبوابة التوقيع والتكافؤ والتراجع اللحظي عبر `@rollback` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 08 — التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md) |
| **الحزم الفعلية** | `mlflow-skinny>=2.18`، `sqlalchemy>=2.0`، `alembic>=1.13`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `pandas>=2.2`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) · [`assignment.md`](assignment.md) · [`tests/test_registry_pipeline_checkpoint.py`](tests/test_registry_pipeline_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

اجتياز اختبارات التكامل المستمر لا يكفي لنشر النموذج بأمان؛ إذ تحتاج أنظمة الإنتاج إلى **سجل نماذج (`Model Registry`)** و**خط ترقية وتراجع مؤتمت (`Automated Promotion & Rollback Pipeline`)** يفصل أرقام الإصدارات الثابتة (`v1`، `v2`، `v3`) عن المؤشرات الحية التي تقرأها خدمات الاستدلال.

**لماذا ألغت `MLflow 2.9+` و`MLflow 3.x` مراحل السجل القديمة (`Deprecated Registry Stages`)؟**
كان النموذج القديم يفرض أربع حالات جامدة (`None` / `Staging` / `Production` / `Archived`) عبر دالة `transition_model_version_stage` المهجورة، مما سبّب قيوداً تشغيلية حادة: استحالة تشغيل أكثر من بيئة متوازية (مثل `canary` و`shadow` و`eu-prod`)، وصعوبة فصل حالة التحقق البرمجي عن موضع النشر. استبدلت `MLflow 3.x` هذا النموذج بآليتين متكاملتين نطبقهما فعلياً في [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) فوق قاعدة `SQLite` معزولة (`SQLAlchemy` + `Alembic`):

1. **الأسماء المستعارة (`Model Aliases`) عبر `set_registered_model_alias` و`get_model_version_by_alias`:** تشير خدمة الإنتاج دائماً إلى `@champion`، ويدخل المرشح الجديد تحت `@challenger`، وتُحفظ النسخة المستقرة السابقة تلقائياً تحت `@rollback` قبل كل ترقية لتأمين تراجع لحظي بلا إعادة بناء.
2. **الوسوم غير القابلة للتبديل وتوقيع النموذج (`Immutable Tags` & `infer_signature`):** يحمل كل إصدار مسجّل وسوم النسب (`git_sha`، `dataset_sha256`، `onnx_sha256`) وملف توقيع `model_signature.json` المستنتج عبر `mlflow.models.infer_signature`.
3. **خط تشغيل مؤتمت خماسي المراحل (`5-Step Promotion & Instant Rollback Pipeline`):** ينفّذ [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) السلسلة الكاملة:
   `train_export_onnx -> register_challenger -> signature_and_skew_parity_gate -> promote_to_champion_saving_rollback -> instant_alias_rollback`، فيحجب الإصدارات المتدهورة أو مخالفة التوقيع قبل المساس بالمؤشر `@champion`، ويعيد `@champion` إلى `@rollback` في جزء من الثانية عند تجاوز معدل أخطاء الإنتاج للعتبة المسموحة.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إدارة مؤشرات النشر في `MLflow 3.x`** | الأسماء المستعارة (`@champion`، `@challenger`، `@rollback`) عبر `set_registered_model_alias` + وسوم التحقق | سجل `Unity Catalog` في بيئات `Databricks` المؤسسية بنفس مفهوم الأسماء المستعارة | استدعاء `transition_model_version_stage` أو مراحل `Staging`/`Production`/`Archived` المهجورة |
| **عقد الإدخال والإخراج وسلامة التصدير** | توقيع `mlflow.models.infer_signature` + فحص تطابق `sklearn` مقابل `onnxruntime` (`atol <= 1e-5`) | إضافة اختبارات شرائح الأعمال (`Business Slice Checks`) للنماذج متعددة الفئات | ترقية إصدار دون التحقق من أسماء الأعمدة أو بصمة `onnx_sha256` |
| **آلية التراجع عند الحوادث (`Rollback`)** | حفظ `@champion` السابق تحت `@rollback` قبل كل ترقية، وإعادة توجيه `@champion` لحظياً | التراجع عبر `GitOps` (`Argo CD` / `Flux`) عند ارتباط النموذج بتغيير في شيفرة الخدمة | حذف الإصدارات السابقة أو كتابة رقم الإصدار `v2` صلباً داخل كود تطبيق الاستدلال |
| **قاعدة بيانات السجل** | `SQLite` معزول داخل `tmp_path` للاختبارات و`Colab`، و`PostgreSQL` في الإنتاج | `MySQL` المدار فقط إن كان هو المعيار المؤسسي القائم | تشغيل السجل على نظام ملفات محلي غير علائقي (`FileStore`) لا يدعم سجل النماذج |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تعتمد على إعادة توجيه الاسم المستعار (`@champion`) وحده للتراجع عندما يرتبط الإصدار الجديد بتغيير غير متوافق في **مخطط واجهة البرمجة (`Breaking API Schema`)** أو في هندسة السمات التي تنتجها خدمة المنبع؛ لأن إعادة `@champion` إلى نسخة قديمة تتوقع أعمدة مختلفة سيسبب فشل `422` أو أخطاء أبعاد في الاستدلال. في حالات تغيير المخطط الجذري، نفّذ نشراً مزدوجاً بإصدار واجهة جديد (`/v2/predict`) مع الاحتفاظ بعقد `/v1/predict` حتى اكتمال الهجرة.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    S1["1. train_export_onnx<br/>sklearn -> ONNX + infer_signature"] --> S2["2. register_challenger<br/>@challenger + Provenance Tags"]
    S2 --> S3{"3. signature_and_skew_parity_gate<br/>Schema + ORT Parity + Golden F1"}
    S3 -- "Reject" --> BLK["Tag gate_status=rejected<br/>@champion Untouched"]
    S3 -- "Pass" --> S4["4. promote_to_champion_saving_rollback<br/>@champion -> @rollback, @challenger -> @champion"]
    S4 -- "Error Rate > SLO" --> S5["5. instant_alias_rollback<br/>Repoint @champion -> @rollback"]
```

### المعادلات الحاكمة لبوابة التكافؤ العددي وقرار التراجع اللحظي

1. **حد انحراف التكافؤ بين التدريب والاستدلال (`Train-vs-Serving Skew Parity`):**
   لضمان خلو تصدير `ONNX` من أي انحراف حسابي أمام خط `scikit-learn` المرجعي على العينة الذهبية $X_{\text{gold}}$:

$$\Delta_{\text{parity}} = \max_{i, c} \left|\, P_{\text{sklearn}}(y = c \mid x_i) - P_{\text{ONNX}}(y = c \mid x_i) \,\right| \le \varepsilon_{\text{tol}} \quad (\varepsilon_{\text{tol}} = 10^{-5})$$

2. **قاعدة التراجع اللحظي عبر الاسم المستعار (`SLO-Triggered Alias Rollback`):**
   إذا تجاوز معدل الأخطاء المرصود في الإنتاج $\hat{e}_{\text{prod}}$ حد اتفاقية مستوى الخدمة $e_{\max}$، يُعاد ربط المؤشر `@champion` ذرياً بالإصدار المحفوظ في `@rollback`:

$$\text{alias}(\text{@champion}) \leftarrow \begin{cases} \text{alias}(\text{@rollback}) & \text{if } \hat{e}_{\text{prod}} > e_{\max} \\ \text{alias}(\text{@champion}) & \text{otherwise} \end{cases}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. استخدام مراحل `MLflow` المهجورة (`Staging`/`Production`)** | تحذيرات إهمال متكررة أو فشل بعد الترقية إلى `MLflow 3.x` | الاعتماد على `transition_model_version_stage` التي أُلغيت لصالح الأسماء المستعارة | استخدام `set_registered_model_alias` و`get_model_version_by_alias` (`@champion`، `@challenger`، `@rollback`) |
| **2. ترقية نموذج لم يجتز بوابة التحقق** | وصول نموذج متدهور أو غير مفحوص إلى زيارات العملاء | استدعاء الترقية دون التحقق من وسم `gate_status == "passed"` وبيانات الاعتماد | فرض فحص `gate_status` و`approved_by` و`ticket_id` ورفع `PermissionError` عند أي مخالفة |
| **3. انحراف توقيع السمات بين التدريب والخدمة** | أخطاء `KeyError` أو ترتيب خاطئ للأعمدة في بيئة الإنتاج | تسجيل ملف `model.onnx` دون مطابقة `model_signature.json` أمام أعمدة العينة الذهبية | التحقق من تطابق أعمدة `infer_signature` في `signature_and_skew_parity_gate` وحجب المخالف |
| **4. تعذّر التراجع السريع أثناء حادث إنتاجي** | الحاجة لإعادة تدريب أو إعادة بناء الحاوية لأربعين دقيقة | عدم حفظ النسخة السابقة في مؤشر `@rollback` عند ترقية نسخة جديدة | نقل `@champion` السابق آلياً إلى `@rollback` داخل خطوة الترقية قبل تحديث `@champion` |
| **5. تلوث المستودع بملفات `mlruns/` أو `mlflow.db`** | ظهور قواعد بيانات مؤقتة في `git status` وتصادم الاختبارات المتوازية | تشغيل `MlflowClient()` دون `tracking_uri` و`artifact_location` معزولين | عزل `sqlite:///{tmp}/mlflow.db` ومجلد المخرجات داخل `tmp_path` أو `TemporaryDirectory` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/model_registry_pipeline.py`](examples/model_registry_pipeline.py) خط الترقية والتراجع المؤتمت بالكامل فوق قاعدة `MLflow SQLite` معزولة: يسجل ويرقّي `v1` ثم `v2` (مع حفظ `v1` في `@rollback`)، يحجب `v3` المتدهور عند بوابة التوقيع والتكافؤ، ثم يحاكي ارتفاع معدل الأخطاء ليعيد `@champion` لحظياً إلى `v1`.

```bash
# تشغيل خط سجل النماذج والترقية والتراجع المؤتمت في مسار مؤقت معزول
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/model_registry_pipeline.py

# تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_registry_pipeline_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية `MLflow 3.x` للأسماء المستعارة بدلاً من المراحل المهجورة (25 دقيقة):** استيعاب جداول سجل النماذج في `SQLite` ودور `@champion` و`@challenger` و`@rollback`.
2. **التدريب والتصدير والتسجيل مع `infer_signature` (40 دقيقة):** تنفيذ خطوات `train_export_onnx` و`register_challenger` في [`notebook.ipynb`](notebook.ipynb).
3. **بوابة التوقيع والتكافؤ والترقية والتراجع اللحظي (35 دقيقة):** تجربة حجب المرشح المتدهور `v3` وإعادة توجيه `@champion` لحظياً عند خرق معدل الأخطاء.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [MLflow Official Docs — ML Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — المرجع الرسمي لإدارة الإصدارات والأسماء المستعارة (`Aliases`) والوسوم في `MLflow 3.x`.
- [MLflow Official Docs — Model Signatures & Input Examples](https://mlflow.org/docs/latest/ml/model/signatures/) — توثيق استنتاج وفرض توقيع النموذج (`infer_signature`) قبل النشر.
- [MLflow Python API — `MlflowClient` Reference](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html) — مرجع دوال `create_registered_model` و`create_model_version` و`set_registered_model_alias` و`get_model_version_by_alias`.
- [Google Cloud Architecture — MLOps Continuous Delivery & Automation Pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — المرجع المعماري لخطوط التدريب والتحقق والترقية المؤتمتة.
- [SQLAlchemy 2.0 Official Documentation](https://docs.sqlalchemy.org/en/20/) — فحص جداول سجل النماذج العلائقي (`registered_models`، `model_versions`، `registered_model_aliases`).
- [Alembic Official Documentation](https://alembic.sqlalchemy.org/en/latest/) — التحقق من إصدار مخطط قاعدة بيانات سجل `MLflow`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — إدارة سجل النماذج وبناء خطوط الترقية الآمنة إلى الإنتاج.
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — ربط إصدارات السجل بإيداعات الشيفرة وبوابات الأتمتة.

[المحطة السابقة: التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات النشر السحابي](../10-cloud-deployment-basics/README.md)
