# حزمة البداية (`Starter Kit`) — مشروع المستوى المتوسط: نشر آلي للنموذج عبر `CI/CD`

حزمة إنتاجية متكاملة لمشروع المستوى الثاني تجمع التحقق من عقود البيانات عبر `Pandera`، وتدريب وتصدير `scikit-learn` إلى `ONNX`، والتسجيل بأسماء مستعارة حديثة (`@challenger` و`@champion` و`@rollback`) في `MLflow 3.x` فوق قاعدة `SQLite` معزولة، وبوابة الترقية ضد النموذج الحالي في الإنتاج (`@champion`)، وموجّه `FastAPI` ثنائي النسخ (`Shadow` + `Canary`) مع مقاييس `Prometheus` والتراجع الآلي، إضافة إلى `Dockerfile` متعدد المراحل وسير عمل `GitHub Actions` وملف `Kubernetes`.

## بنية الملفات

- [`pyproject.toml`](pyproject.toml) — تعريف الحزمة والاعتماديات ومجموعات التطوير (`PEP 735`).
- [`ml_cd_pkg/`](ml_cd_pkg/__init__.py) — الحزمة المعيارية:
  - [`schemas.py`](ml_cd_pkg/schemas.py) — عقود `Pydantic v2` الصارمة (`extra="forbid"`).
  - [`contracts.py`](ml_cd_pkg/contracts.py) — عقود `Pandera` لبيانات التدريب والاستدلال.
  - [`train_and_register.py`](ml_cd_pkg/train_and_register.py) — التدريب وتصدير `ONNX` وفحص التكافؤ العددي وتسجيل `@challenger` في `MLflow` مع `infer_signature`.
  - [`promotion_gate.py`](ml_cd_pkg/promotion_gate.py) — بوابة مقارنة `@challenger` أمام النموذج الحالي في الإنتاج (`@champion`) على العينة الذهبية وزمن `p95`، وترقية `@champion` مع حفظ `@rollback`.
  - [`router_app.py`](ml_cd_pkg/router_app.py) — موجّه `FastAPI` ثنائي النسخ (`Shadow` + `Canary`) بمقاييس `Prometheus` معزولة وتراجع آلي عند خرق `SLO` + مدقّق البنية التحتية.
- [`train_and_register.py`](train_and_register.py) و[`promotion_gate.py`](promotion_gate.py) و[`deploy_pipeline.py`](deploy_pipeline.py) — نقاط التشغيل المباشر من سطر الأوامر ومصنع `uvicorn`.
- [`Dockerfile`](Dockerfile) و[`.dockerignore`](.dockerignore) و[`ml-cd.reference.yml`](ml-cd.reference.yml) و[`k8s-canary.yaml`](k8s-canary.yaml) — ملفات الحاوية وخط `GitHub Actions` وملف `Kubernetes`.

## التشغيل السريع محلياً

```bash
# تشغيل دورة التسليم الكاملة داخل مجلد مؤقت معزول (صفر ملفات mlruns متبقية)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 deploy_pipeline.py

# تشغيل اختبارات القبول للمشروع الختامي (16 اختباراً معزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v ../tests/test_capstone.py
```

## التحقق من بناء الحاوية (عند توفر `Docker`)

```bash
DOCKER_BUILDKIT=1 docker build -t ml-cd-router:v2.0.0 -f Dockerfile .
docker run --rm -p 8000:8000 ml-cd-router:v2.0.0
```
