# حزمة البداية — نظام مراقبة وتنبيهات انحراف النماذج (`Monitoring and Drift Alerts`)

حزمة تنفيذية متكاملة لمشروع المستوى المتقدم تبني خدمة `FastAPI` حية تجمع كشف الانحراف متعدد الإشارات (`KS` و`PSI` و`Jensen-Shannon` و`Chi-Squared`)، ومقاييس `Prometheus` المعزولة (`/metrics`)، وتنقيح الأسرار وبيانات `PDPL` السعودية في سجل التنبيهات `JSONL` مع منع التكرار، وخط إعادة تدريب آلي حقيقي يمر بعقد `Pandera` والتصدير إلى `ONNX` وتسجيل الأسماء المستعارة `@challenger` و`@champion` و`@rollback` في `MLflow 3.x` داخل مسار `SQLite` معزول.

## بنية الحزمة (`starter/`)

- [`pyproject.toml`](pyproject.toml) — تعريف الاعتماديات ومجموعة الاختبار وفق `PEP 735`.
- [`compose.yaml`](compose.yaml) — توصيف تشغيلي ثنائي الخدمات (`drift-monitor-api` + `prometheus`) بصور مثبّتة ومجسات صحية وشبكة داخلية معزولة.
- [`drift_alert_service.py`](drift_alert_service.py) — نقطة تشغيل سطر الأوامر لاختبار الدورة الكاملة عبر `httpx.ASGITransport` داخل مسار مؤقت معزول.
- `drift_ops_pkg/`:
  - `schemas.py` — عقود `Pydantic v2` ومخطط `Pandera` الصارم لدفعات إعادة التدريب.
  - `drift_monitor.py` — محرك `scipy.stats.ks_2samp` و`PSI` عبر `10` شرائح كمية و`jensenshannon` و`chi2_contingency` وفحص `TTL` وسجل `CollectorRegistry` المعزول.
  - `alerts.py` — موجه التنبيهات حسب الخطورة مع منع التكرار وتنقيح الأسرار وبيانات `PDPL` دون إتلاف معرّفات `OTel`.
  - `retrainer.py` — بوابة عزل `Pandera` وتدريب `scikit-learn` وتصدير `skl2onnx` والتحقق العددي عبر `onnxruntime` والترقية الذرية في `MLflow 3.x`.
  - `app.py` — تطبيق `FastAPI` بدورة حياة `lifespan` ومسارات `/healthz` و`/readyz` و`/v1/monitor/evaluate` و`/v1/retrain/trigger` و`/metrics`.

## التشغيل السريع والاختبار

```bash
# 1. تشغيل دورة المراقبة وإعادة التدريب الكاملة في مسار مؤقت معزول
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 drift_alert_service.py

# 2. تشغيل حزمة اختبارات القبول الكاملة (15 اختباراً حتمياً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v ../tests/test_capstone.py
```

## خطوات التطوير والتوسعة المقترحة

1. أضف قاعدة تأكيد نافذتين حرجتين متتاليتين (`2` نوافذ متتالية) قبل استدعاء `/v1/retrain/trigger` تلقائياً لمنع الإنذارات المتذبذبة.
2. اربط `AlertDispatcher` بنقطة `webhook` داخلية مؤمّنة بتوقيع `HMAC-SHA256` مع سياسة إعادة محاولة محدودة.
3. وسّع المقاييس في `CollectorRegistry` لتشمل تتبع كمون التوليد وزمن أول رمز (`TTFT`) وميزانية التكلفة للنماذج اللغوية في المحطة `15`.
