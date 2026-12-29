[المحطة السابقة: الاختبارات وقابلية التكرار](../../level-1-beginner/05-testing-and-reproducibility/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md)

# المحطة 06 — تتبع تجارب التعلم الآلي (`Experiment Tracking`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/06-experiment-tracking/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` معمارية `MLflow` بقاعدة `SQLite`/`SQLAlchemy`/`Alembic` وتوثيق النسب + `40 د` تدريب تكراري عبر `SGDClassifier.partial_fit` وتسجيل منحنيات الحقب `step=epoch` + `35 د` حفظ مخرجات `ONNX` وتوقيع النموذج `infer_signature` ومصفوفة الالتباس والاستعلام عبر `search_runs` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المبتدئ — واجهة برمجة لنموذج داخل حاوية `Docker`](../../level-1-beginner/project-dockerized-model-api/README.md) |
| **الحزم الفعلية** | `mlflow-skinny>=2.18`، `sqlalchemy>=2.0`، `alembic>=1.13`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `pandas>=2.2`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/experiment_tracker.py`](examples/experiment_tracker.py) · [`assignment.md`](assignment.md) · [`tests/test_experiment_tracking_checkpoint.py`](tests/test_experiment_tracking_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تشغيل عشرات تجارب المعاملات الفائقة (`Hyperparameter Sweeps`) وحفظ نتائجها في أسماء مجلدات مثل `model_final_v3_best` ينهار فور انتقال الفريق إلى الإنتاج بسبب أربعة أعطال شائعة:

1. **فقدان منحنى التعلّم عبر الحقب (`Loss of Step-Wise Metric Curves`):** حفظ قيمة `val_f1` النهائية فقط يخفي الإفراط في التخصيص (`Overfitting`) أو تذبذب `val_loss` خلال التدريب. نستخدم `MlflowClient.log_metric(..., step=epoch)` مع `SGDClassifier.partial_fit` لتسجيل كل حقبة واسترجاع السلسلة كاملة عبر `client.get_metric_history()`.
2. **انقطاع نسب التجربة (`Broken Provenance`):** معرفة أن `alpha=0.01` حقق `F1=0.91` لا تفيد إن لم نعرف أي إيداع `Git` وأي نسخة بيانات وأي ملف قفل حزم أنتجته. يفرض المختبر تسجيل وسوم النسب الثلاثة (`git_sha`، `dataset_sha256`، `uv_lock_sha256`) في كل تشغيل.
3. **الاعتماد على مخرجات `pickle` أو تسريب مجلدات `mlruns/` في جذر المستودع:** تسجيل النماذج بصيغة `pickle` يخلق مخاطر أمنية وتوافقية، وتشغيل `MLflow` بمسار افتراضي ينثر مجلدات `mlruns/` داخل جذر العمل. في [`examples/experiment_tracker.py`](examples/experiment_tracker.py) نعزل قاعدة البيانات `sqlite:///{tmp_dir}/mlflow.db` ومجلد المخرجات داخل مسار معزول، ونسجل ملف `model.onnx` (محققاً بالتكافؤ العددي مع `onnxruntime`)، وتوقيع النموذج (`mlflow.models.infer_signature`) كملف `JSON`، ومصفوفة الالتباس `confusion_matrix.json`.
4. **اختيار النموذج يدوياً بدلاً من الاستعلام البرمجي:** بدل المقارنة البصرية المعرّضة للخطأ، نستعلم من مخزن `SQLite` عبر `client.search_runs(..., order_by=["metrics.val_f1 DESC", "metrics.val_loss ASC"])` مع إمكانية فرض سقف صارم لخسارة التحقق (`max_val_loss`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مخزن تتبع التجارب** | `MLflow` (`mlflow-skinny`) بقاعدة علائقية (`SQLite` محلياً، `PostgreSQL` للفِرَق عبر `SQLAlchemy` + `Alembic`) | `Weights & Biases` أو `Neptune` لفرق التدريب العميق التي تحتاج لوحات مقارنة سحابية فورية | استخدام مخزن الملفات النصي `mlruns/` المشترك على القرص أو جداول `CSV` اليدوية |
| **صيغة مخرجات النموذج المسجلة** | `model.onnx` + `model_signature.json` (`infer_signature`) + `confusion_matrix.json` عبر `log_artifact` | `safetensors` مع ملف بيان `config.json` لنماذج `PyTorch` و`Transformers` | حفظ ملفات `.pkl` خام بدون توقيع إدخال/إخراج (`Signature`) أو اختبار تكافؤ |
| **واجهة البرمجة في الأتمتة و`CI`** | كائن `MlflowClient(tracking_uri=...)` المعزول والآمن للتشغيل المتوازي | واجهة `mlflow.start_run()` المختصرة داخل دفاتر التجارب الفردية بعد ضبط `tracking_uri` صراحةً | الاعتماد على حالة عالمية ضمنية تكتب في `cwd/mlruns` أثناء اختبارات `pytest -n auto` |
| **استعلام واختيار المرشح** | `client.search_runs(filter_string=..., order_by=...)` مع قيد جودة وخسارة | استعلامات `SQL` مباشرة على `PostgreSQL` فقط لتقارير المستودعات التحليلية للقراءة فقط | اختيار النموذج يدوياً من لقطة شاشة أو بناءً على دقة التدريب (`train_loss`) وحدها |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم قاعدة `SQLite` محلية مشتركة (`sqlite:///mlflow.db`) كخادم تتبع مركزي لعشرات العمال المتزامنين يكتبون في آنٍ واحد (`Concurrent Multi-Node Sweeps`)؛ إذ يفرض `SQLite` قفل كتابة على مستوى الملف مما يسبب أخطاء `database is locked`. في بيئات الفرق ومتعددة العقد، انقل الخلفية إلى **`PostgreSQL`** مع مخزن كائنات مستقل (`S3` / `MinIO` / `GCS`) للمخرجات الثقيلة مع إبقاء نفس واجهة `MlflowClient` تماماً.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    DATA["1. Versioned Split<br/>dataset_sha256 + git_sha + uv_lock_sha256"] --> SWEEP["2. Iterative SGD Sweep<br/>partial_fit (step=1..12)"]
    SWEEP --> DB["3. MLflow SQLite Backend<br/>SQLAlchemy + Alembic Migrations"]
    SWEEP --> ART["4. Safe Artifacts<br/>model.onnx + model_signature.json + confusion_matrix.json"]
    DB --> QUERY["5. client.search_runs()<br/>ORDER BY val_f1 DESC, val_loss ASC"]
```

### المعادلات الحاكمة لتقييم التجارب واختيار المرشح الأفضل

1. **خسارة الإنتروبيا المتقاطعة الثنائية عبر الحقب (`Epoch Validation Log-Loss`):**
   في كل حقبة $t \in \{1, \dots, T\}$، نسجّل خسارة التحقق للانحدار اللوجستي التكراري (`SGDClassifier(loss="log_loss")`) لتتبع التقارب واكتشاف الإفراط في التخصيص:

$$\mathcal{L}_{\text{val}}^{(t)} = -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \left[\, y_i \log(\hat{p}_i^{(t)}) + (1 - y_i)\log(1 - \hat{p}_i^{(t)}) \,\right]$$

2. **معيار `F1` المقيد بميزانية الخسارة لاختيار المرشح (`Constrained Candidate Selection`):**
   يختار استعلام `client.search_runs()` التشغيل الذي يعظّم `val_f1` ضمن التشغيلات المكتملة التي تحقق سقف الخسارة $\tau_{\text{loss}}$، مع كسر التعادل لصالح أقل `val_loss`:

$$r^{*} = \arg\max_{r \in \mathcal{R}_{\text{FINISHED}},\; \mathcal{L}_{\text{val}}(r) \le \tau_{\text{loss}}} F_{1}(r), \qquad F_1 = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب `mlruns/` أو `mlflow.db` داخل المستودع** | ملفات غير متتبعة في `git status` وتصادم بين الاختبارات المتوازية | عدم تمرير `tracking_uri` و`artifact_location` معزولين داخل `TemporaryDirectory`/`tmp_path` | إنشاء `MlflowClient(tracking_uri=f"sqlite:///{tmp}/mlflow.db")` مع `artifact_location=art_dir.as_uri()` |
| **2. تعارض نسخ مخطط قاعدة البيانات** | فشل فتح `mlflow.db` بعد ترقية نسخة `MLflow` | إهمال تتبع ترقيات `Alembic` أو الكتابة من نسختي `MLflow` متباينتين على نفس القاعدة | فحص جدول `alembic_version` عبر `MigrationContext` وتوحيد نسخة `mlflow-skinny` في `pyproject.toml` |
| **3. مخرج نموذج غير قابل للتحقق من أبعاده** | خطأ أبعاد عند تحميل النموذج في خدمة الاستدلال لاحقاً | حفظ أوزان النموذج دون توقيع الإدخال والإخراج (`Model Signature`) | استخراج التوقيع عبر `mlflow.models.infer_signature(x_sample, probs)` وحفظه كملف `model_signature.json` |
| **4. قفل قاعدة `SQLite` في التشغيل المتوازي** | `sqlite3.OperationalError: database is locked` | تشارك عدة عمليات ملف `mlflow.db` واحد أثناء الكتابة الكثيفة | عزل قاعدة لكل اختبار عبر `tmp_path` في `CI`، واستخدام `PostgreSQL` في بيئة الفريق المشتركة |
| **5. ضجيج سجل `mlflow.agent.hint` في `CI`** | رسائل إعلامية غير مرغوبة تلوث مخرجات السكربتات | عدم ضبط متغير البيئة `MLFLOW_DISABLE_AGENT_HINT=1` قبل استيراد `mlflow` | ضبط `os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")` في أعلى الوحدة قبل الاستيراد |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/experiment_tracker.py`](examples/experiment_tracker.py) مسحاً كاملاً لخمس تجارب حقيقية لخوارزمية `SGDClassifier` داخل مخزن `MLflow SQLite` معزول بالكامل، ويفحص جداول `SQLAlchemy` ونسخة `Alembic`، ويسجل منحنيات الحقب ووسوم النسب ومخرجات `ONNX` وتوقيع النموذج ومصفوفة الالتباس، ثم يختار أفضل مرشح عبر `client.search_runs()`.

```bash
# تشغيل مسح تجارب MLflow SQLite المعزول وطباعة جدول المقارنة
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 examples/experiment_tracker.py

# تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_experiment_tracking_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية `MLflow` بقاعدة `SQLite` و`SQLAlchemy` و`Alembic` (25 دقيقة):** استيعاب فصل مخزن البيانات الوصفية (`Backend Store`) عن مخزن المخرجات (`Artifact Store`).
2. **التدريب التكراري وتسجيل منحنيات الحقب (40 دقيقة):** تشغيل `partial_fit` عبر `12` حقبة واسترجاع المنحنى عبر `get_metric_history()` في [`notebook.ipynb`](notebook.ipynb).
3. **المخرجات الآمنة (`ONNX` + `infer_signature`) والاستعلام البرمجي (35 دقيقة):** التحقق من ملفات `model.onnx` و`model_signature.json` و`confusion_matrix.json` والاستعلام عبر `search_runs()`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [MLflow Official Documentation — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) — المرجع الرسمي لتتبع المعاملات والمقاييس والوسوم والمخرجات وبنية المخزن الخلفي.
- [MLflow Official Documentation — Model Signatures & Input Examples](https://mlflow.org/docs/latest/ml/model/signatures/) — توثيق استنتاج توقيع النموذج (`infer_signature`) لضمان عقود الإدخال والإخراج.
- [MLflow Python API — `MlflowClient` Reference](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html) — المرجع البرمجي لدوال `create_run` و`log_metric` و`get_metric_history` و`search_runs`.
- [SQLAlchemy 2.0 Official Documentation](https://docs.sqlalchemy.org/en/20/) — محرك الاتصال وفحص المخطط الذي يعتمد عليه `MLflow` في قواعد البيانات العلائقية.
- [Alembic Official Documentation](https://alembic.sqlalchemy.org/en/latest/) — أداة إدارة ترقيات مخطط قاعدة البيانات (`alembic_version`) داخل مخزن تتبع `MLflow`.
- [scikit-learn Documentation — `SGDClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html) — التدريب التكراري عبر `partial_fit` وخسارة `log_loss` ومعامل التنظيم `alpha`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — تتبع تجارب تعلّم الآلة ومقارنة التشغيلات وربطها بمخرجات النماذج في الإنتاج.
- [StatQuest — Machine Learning (قائمة تشغيل شاملة، 106 دروس)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN)* — شرح منهجي للتنظيم (`L2` / `ElasticNet`) ومصفوفة الالتباس ومقاييس `F1` وخسارة التحقق.

[المحطة السابقة: الاختبارات وقابلية التكرار](../../level-1-beginner/05-testing-and-reproducibility/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md)
