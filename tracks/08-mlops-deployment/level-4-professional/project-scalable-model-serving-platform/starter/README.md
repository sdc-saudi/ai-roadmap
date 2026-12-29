# دليل التشغيل والتطوير — مشروع التخرج (`Scalable Model Serving Platform`)

يجمع هذا المجلد البنية التنفيذية الكاملة لمشروع التخرج النهائي في مسار عمليات التعلّم الآلي (`Track 08`): منصة تقديم نماذج `ONNX` وبوابة نماذج لغوية ببث `SSE` متكاملة مع سجل `MLflow 3.x` المعزول، وأوزان `safetensors`، وموجه الكناري والظل، وتنقيح بيانات `PDPL` السعودية، ومراقبة `Prometheus` و`OpenTelemetry`، وبوابة الإطلاق ككود.

## مكونات المجلد (`starter/`)

- `platform_pkg/models.py`: عقود `Pydantic v2` الصارمة لمسارات الاستدلال والمحادثة والانحراف وبوابة الإطلاق.
- `platform_pkg/registry.py`: تدريب `scikit-learn`، تصدير `skl2onnx` و`safetensors` مع بيان `SHA-256`، وإدارة الأسماء المستعارة `@champion` و`@challenger` و`@rollback` في `MLflow 3.x` معزول داخل `SQLite`.
- `platform_pkg/router.py`: موجه حتمي للنشر الكناري والتنفيذ في الظل (`Canary & Shadow`) مع تراجع تلقائي عند خرق حد الأخطاء.
- `platform_pkg/telemetry.py`: سجل `Prometheus CollectorRegistry` معزول، ومزود `OpenTelemetry SDK` محلي لمقاييس `gen_ai.*`، ومنقّح آمن ضد طمس المعرّفات السداسية للأسرار وبيانات `PDPL`.
- `platform_pkg/drift_and_gate.py`: كشف الانحراف عبر `scipy.stats.ks_2samp` و`PSI` بعشر شرائح، وبوابة إطلاق ككود تتحقق من الدقة وبصمة `SHA-256` والثغرات وإقامة البيانات قبل الترقية.
- `platform_pkg/app.py` و`platform_pkg/asgi.py`: تطبيق `FastAPI` الحي بمسارات `/healthz` و`/readyz` و`/metrics` و`/v1/predict` و`/v1/chat/completions` و`/v1/drift/evaluate` و`/v1/release/gate`.
- `Dockerfile` و`.dockerignore` و`compose.yaml`: تغليف متعدد المراحل عبر `uv` ومستخدم غير جذري `UID 10001` ومكدس متعدد الخدمات (`api` و`mlflow` و`prometheus` و`grafana`).
- `monitoring/prometheus-rules.yaml` و`monitoring/grafana-dashboard.json`: قواعد استهلاك ميزانية الأخطاء متعددة النوافذ ولوحة `Grafana` القياسية.
- `locustfile.reference.py`: مخطط اختبار ضغط عبر `Locust` يستهدف `/v1/predict` و`/v1/chat/completions`.
- `adr_pdpl_finops.md`: سجل القرار المعماري لامتثال `PDPL` واقتصاديات الحوسبة `FinOps`.

## التشغيل المحلي السريع

```bash
# 1. تشغيل الاختبار الدخاني الكامل للمنصة داخل مجلد مؤقت معزول (بلا أي بقايا mlruns)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 starter/serving_platform.py

# 2. تشغيل حزمة اختبارات القبول الشاملة عبر pytest
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_capstone.py
```

## البناء والتشغيل عبر `Docker Compose`

```bash
cd starter
uv lock
docker compose up --build -d
curl -s http://127.0.0.1:8000/readyz
```
