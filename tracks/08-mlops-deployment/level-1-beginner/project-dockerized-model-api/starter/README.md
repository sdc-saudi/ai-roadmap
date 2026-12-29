# حزمة البداية — `model_api_pkg` | مشروع المستوى المبتدئ (`Dockerized Model API`)

حزمة `Python` إنتاجية متعددة الوحدات لمشروع **واجهة برمجة لنموذج داخل حاوية `Docker`**، تجمع عقود `Pandera` الصارمة، وتصدير `scikit-learn` إلى `ONNX` مع التحقق من بصمة `SHA-256` والتكافؤ العددي، وخدمة `FastAPI` غير حاصرة مع مقاييس `Prometheus` المعزولة، وملفات `Dockerfile` متعددة المراحل باستخدام `uv` و`compose.yaml` و`.dockerignore` الجاهزة للبناء.

## بنية الحزمة

- [`pyproject.toml`](pyproject.toml) — تعريف الحزمة ومجموعات التبعيات وفق `PEP 735` (`[dependency-groups]`).
- [`model_api_pkg/schemas.py`](model_api_pkg/schemas.py) — عقود `Pydantic v2` الصارمة (`extra="forbid"`) للطلبات والاستجابات والبيان التشفيري.
- [`model_api_pkg/contracts.py`](model_api_pkg/contracts.py) — عقد `Pandera` المشترك بين التدريب والاستدلال لمنع انجراف المخطط والقيم الفارغة والفئات الباطلة.
- [`model_api_pkg/training.py`](model_api_pkg/training.py) — تدريب خط `ColumnTransformer + LogisticRegression` محايد للمنطقة (`region`) وتصديره عبر `skl2onnx` مع بوابة التكافؤ العددي `atol=1e-5` وبيان `SHA-256`.
- [`model_api_pkg/app.py`](model_api_pkg/app.py) — مصنع تطبيق `FastAPI` بدورة `lifespan` وإحماء تلقائي، ونقاط `/healthz` و`/readyz` و`/v1/predict` (عبر `asyncio.to_thread`) و`/metrics` بسجل `CollectorRegistry` معزول، ومدقّق ملفات الحاوية (`Dockerfile` و`.dockerignore` و`compose.yaml`).
- [`train_export_onnx.py`](train_export_onnx.py) — نقطة دخول مستقلة لتدريب النموذج وتصدير `.onnx` و`manifest.json`.
- [`model_api.py`](model_api.py) — نقطة دخول تشغيل `uvicorn model_api:app` والتحقق الفوري داخل الذاكرة عبر `httpx.ASGITransport`.
- [`Dockerfile`](Dockerfile) و[`.dockerignore`](.dockerignore) و[`compose.yaml`](compose.yaml) — حزمة الحاوية الإنتاجية متعددة المراحل بمستخدم غير جذري `UID 10001` وفحص `/readyz` الحقيقي.

## التشغيل السريع

```bash
# 1. تصدير نموذج ONNX والتحقق من التكافؤ العددي في مجلد مؤقت
PYTHONDONTWRITEBYTECODE=1 python3 train_export_onnx.py

# 2. تشغيل التحقق الشامل للخدمة (FastAPI + ONNX + Prometheus + تدقيق الحاوية)
PYTHONDONTWRITEBYTECODE=1 python3 model_api.py

# 3. تشغيل حزمة اختبارات القبول من مجلد المشروع (16 اختباراً حتمياً)
cd .. && PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py

# 4. بناء وتشغيل الحاوية عند توفر Docker محلياً
docker build -t sdc-credit-risk-api:1.0.0 .
docker compose up --build
```

[العودة إلى صفحة المشروع](../README.md)
