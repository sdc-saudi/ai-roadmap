# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تقديم النماذج عبر REST وFastAPI وONNX Runtime (`REST Serving and FastAPI`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من خدمة استدلال حقيقية عبر `FastAPI` و`Pydantic v2` و`scikit-learn` و`skl2onnx` و`onnxruntime` و`prometheus-client` و`httpx`: تصدير `ONNX` وإثبات التكافؤ العددي (`atol=1e-5`)، وفحص بصمة `SHA-256` والإحماء داخل `lifespan`، وفصل `/healthz` عن `/readyz` (`503` عند العطل)، والتفويض غير الحاصر عبر `asyncio.to_thread`، وتصدير مقاييس `/metrics` المعزولة.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_onnx_serving_checkpoint.py`](tests/test_onnx_serving_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التدريب وتصدير `ONNX` و`SHA-256`** | ملف `.onnx` + `manifest.json` صالح | تصدير `Pipeline` عبر `skl2onnx` وتطابق البصمة التشفيرية المحسوبة مع البيان |
| **التكافؤ العددي `sklearn` مقابل `ORT`** | `atol=1e-5` وتطابق تصنيف `100%` | مقارنة احتمالات `predict_proba` مع مخرجات `onnxruntime.InferenceSession` |
| **فصل `/healthz` عن `/readyz`** | `200` للنبض و`503` عند غياب أو تلف النموذج | التحقق من استمرار `/healthz=200` مع إرجاع `/readyz=503` و`/v1/predict=503` عند تلف `SHA-256` |
| **عقود `Pydantic v2` الصارمة (`422`)** | رفض الحقول الإضافية و`NaN` والأبعاد الخاطئة | رفض `extra` ودفعة فارغة وعدد خصائص غير `4` وقيمة `NaN`/`Inf` برمز `422` |
| **الاستدلال الدُفعي غير الحاصر** | `POST /v1/predict` بدفعة متعددة العينات | تشغيل الاستدلال عبر `asyncio.to_thread` وإرجاع احتمالات متسقة مع `ONNX Runtime` |
| **مقاييس `Prometheus` المعزولة (`/metrics`)** | `CollectorRegistry` منفصل لكل تطبيق | ظهور `ml_inference_requests_total` و`ml_inference_latency_seconds` و`ml_model_ready` بلا تضارب |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص التصدير إلى `ONNX` والتكافؤ العددي (10 دقائق)
راجع دالتي `train_and_export_onnx_artifact()` و`verify_sklearn_onnx_parity()` في [`examples/onnx_serving_api.py`](examples/onnx_serving_api.py) وتأكد من:
1. تعطيل `zipmap` (`options={id(clf): {"zipmap": False}}`) للحصول على مصفوفة احتمالات `float32` مباشرة.
2. تحقق `max_abs_diff <= 1e-5` وتطابق التصنيفات بنسبة `100%` عبر عينة تقييم حتمية.

### المهمة 2 — تدقيق `lifespan` وفصل `/healthz` عن `/readyz` ومقاييس `/metrics` (10 دقائق)
شغّل [`examples/onnx_serving_api.py`](examples/onnx_serving_api.py) ولاحظ:
1. كيف يرفض التطبيق بدء الجاهزية ويعيد `503` في `/readyz` عند تعديل بايت واحد في ملف `.onnx` بينما يبقى `/healthz` على `200 OK`.
2. كيف يتيح `CollectorRegistry()` المعزول تشغيل عشرات التطبيقات بالتوازي داخل `pytest -n auto` دون خطأ تكرار السلاسل الزمنية.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`tamper_and_batch_serving_challenge`):
1. أنشئ مجلداً مؤقتاً صدّر فيه النموذج عبر `train_and_export_onnx_artifact()`، ثم شغّل خدمة `FastAPI` عبر `httpx.ASGITransport` ونفّذ طلباً دُفعياً لثلاث عينات (مرتفعة ومتوسطة ومنخفضة الخطورة) وتأكد من عودة رمز `200` وارتفاع عداد `/metrics`.
2. انسخ الملفات إلى مجلد ثانٍ وعدّل بايتاً واحداً في `risk_classifier.onnx`، ثم أنشئ تطبيقاً ثانياً وأثبت أن `/healthz` يرجع `200` بينما `/readyz` و`/v1/predict` يرجعان `503` مع `ml_model_ready 0.0` في `/metrics`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/onnx_serving_api.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_onnx_serving_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 04

- [ ] استيعاب تصدير `scikit-learn` إلى `ONNX` وإثبات التكافؤ العددي (`atol=1e-5`).
- [ ] التحقق من فحص بصمة `SHA-256` والإحماء داخل `FastAPI lifespan` وفصل `/healthz` عن `/readyz`.
- [ ] التأكد من تنفيذ استدلال `CPU` عبر `asyncio.to_thread` وعزل سجل `Prometheus`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_onnx_serving_checkpoint.py`](tests/test_onnx_serving_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
