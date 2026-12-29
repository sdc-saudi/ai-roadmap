[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة السابقة: الاختبارات وقابلية التكرار](../05-testing-and-reproducibility/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)

# مشروع المستوى المبتدئ — واجهة برمجة لنموذج داخل حاوية Docker (`Dockerized Model API`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — مشروع المستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **480 دقيقة (`8 ساعات`)** (`90 د` عقود `Pandera` والتدريب وتصدير `ONNX` + `120 د` خدمة `FastAPI` بدورة `lifespan` و`Prometheus` + `120 د` بناء حزمة `Dockerfile` متعددة المراحل و`compose.yaml` + `150 د` اختبارات القبول والتوثيق ومعرض الأعمال) |
| **بيئة التشغيل** | `local_docker` (اختبارات `pytest` و`httpx.ASGITransport` تعمل محلياً على `CPU` بلا اشتراط خادم خارجي، مع `Dockerfile` و`compose.yaml` قابلين للبناء مباشرةً عبر `Docker`) |
| **المتطلبات السابقة** | إكمال محطات المستوى المبتدئ (`01`، `03`، `04`، `05`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `pandera>=0.22`، `pandas>=2.2`، `prometheus-client>=0.21`، `httpx>=0.27`، `numpy>=1.26`، `pyyaml>=6.0` |
| **الشهادة المقترحة** | [GitHub Foundations (GH-900)](https://learn.microsoft.com/en-us/credentials/certifications/github-foundations/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/compose.yaml`](starter/compose.yaml) · [`tests/test_capstone.py`](tests/test_capstone.py) |

## المشكلة الهندسية ونطاق المشروع

يدمج هذا المشروع الختامي المهارات الهندسية للمستوى الأول كاملة في حزمة نشر واحدة قابلة للتدقيق والتشغيل في بيئة حقيقية، مع التخلّص النهائي من ملفات `.pkl` غير الآمنة وقوالب `Dockerfile` المكسورة (`COPY requirements.txt` غير الموجودة أو فحوص `HEALTHCHECK` الوهمية):

1. **عقد بيانات موحّد (`Pandera`) + نموذج `ONNX` محقّق بالتشفير:** يتشارك التدريب وواجهة الاستدلال عقد `Pandera` صارماً (`strict=True` و`lazy=True`)، ويُدرّب خط `ColumnTransformer + LogisticRegression` مع إسقاط خاصية `region` المحمية لتحقيق الثبات السلوكي، ثم يُصدّر إلى `credit_risk_model.onnx` مع بيان `manifest.json` يحمل بصمة `SHA-256` واجتياز بوابة التكافؤ العددي `atol=1e-5`.
2. **خدمة `FastAPI` إنتاجية غير حاصرة (`lifespan` + `asyncio.to_thread` + `Prometheus`):** تتحقق دورة `lifespan` من تطابق بصمة `SHA-256` قبل تحميل `onnxruntime.InferenceSession` وتجري إحماءً فورياً، وتفصل `/healthz` (`200`) عن `/readyz` (`503` عند التلف أو غياب البيان)، وتنفّذ الاستدلال الدُفعي عبر `asyncio.to_thread()`، وتنشر مقاييس `/metrics` عبر سجل `CollectorRegistry` معزول لكل تطبيق.
3. **حزمة حاوية `Docker` قابلة للبناء والتشغيل الآمن:** ملف [`starter/Dockerfile`](starter/Dockerfile) متعدد المراحل يعتمد `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` في البناء و`python:3.12-slim-bookworm` في التشغيل، بمستخدم غير جذري `UID 10001`، وأمر `CMD` بصيغة مصفوفة `exec` (`["uvicorn", ...]`) لتلقي `SIGTERM` مباشرةً، وفحص `HEALTHCHECK` حقيقي عبر `urllib.request.urlopen` لنقطة `/readyz`، بالإضافة إلى [`starter/.dockerignore`](starter/.dockerignore) و[`starter/compose.yaml`](starter/compose.yaml) بنظام ملفات قراءة فقط (`read_only: true`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تسلسل النموذج وتقديمه** | `skl2onnx` -> `onnxruntime` داخل `FastAPI` مع تحقق `SHA-256` قبل التحميل | `safetensors` + `PyTorch` عند غياب مشغل مكافئ في `ONNX` | شحن ملفات `.pkl` أو `.joblib` داخل صورة الحاوية دون بصمة أو اختبار تكافؤ |
| **تغليف الحاوية والتبعيات** | بناء متعدد المراحل عبر `uv` + `pyproject.toml` (`PEP 735`) + صورة `-slim-bookworm` | صور `distroless` عند تشديد مساحة الهجوم إلى أقصى حد بعد اكتمال الاختبارات | الاعتماد على `requirements.txt` غير متزامن أو صور `-alpine` التي تفشل مع عجلات `manylinux` |
| **أمان وقت التشغيل والفحوص** | `USER 10001:10001` + `read_only: true` + `exec CMD` + فحص `HTTP /readyz` حقيقي | تشغيل `Kubernetes Readiness/Liveness Probes` على نفس نقطتي `/readyz` و`/healthz` | تشغيل الحاوية بصلاحية `root` أو كتابة `HEALTHCHECK` يطبع `ok` دون استدعاء الخدمة |
| **التحقق من المدخلات والرصد** | `Pydantic v2` (`extra="forbid"`) + `Pandera` + سجل `Prometheus` معزول | تصدير `OTLP` عبر `OpenTelemetry` عند إدارة عشرات الخدمات المصغرة | قبول مدخلات غير مقيدة أو تجاهل مقاييس الكمون ومعدل الأخطاء |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم حاوية `FastAPI` + `ONNX` أحادية النسخة المضمّنة بأوزان ثابتة داخل الصورة إذا كانت أوزان النموذج تتجاوز عدة غيغابايت (مثل النماذج اللغوية الكبيرة `LLMs`) أو تتغير كل بضع دقائق؛ في تلك الحالات افصل الصورة البرمجية عن مخزن النماذج (`Model Registry` + `Object Storage` مثل `S3`/`MinIO`) واستخدم محركات تقديم متخصصة على `GPU` مثل `vLLM` أو `Triton Inference Server`.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    TRAIN["1. train_export_onnx.py<br/>Pandera + sklearn + skl2onnx"] --> ART["2. Verified Artifact<br/>credit_risk_model.onnx + manifest.json (SHA-256)"]
    ART --> API["3. FastAPI + ORT (model_api_pkg)<br/>lifespan SHA-256 + asyncio.to_thread + /metrics"]
    API --> DOCKER["4. Multi-stage uv Dockerfile + compose.yaml<br/>UID 10001 + read_only + HTTP /readyz probe"]
```

### المعادلات الحاكمة للتكافؤ والتحقق من جاهزية الخدمة

1. **بوابة التكافؤ العددي قبل التغليف في الحاوية (`Pre-Build Parity Gate`):**
   لا يُسمح بكتابة `manifest.json` إلا إذا تطابقت احتمالات `scikit-learn` و`ONNX Runtime` على مجموعة التقييم ضمن هامش $\varepsilon = 10^{-5}$ وتطابقت التصنيفات بنسبة `100%`:

$$\max_{1 \le i \le N,\; c \in \{0,1\}} \left|\, P_{\text{sklearn}}(y_i = c \mid x_i) - P_{\text{ORT}}(y_i = c \mid x_i) \,\right| \le 10^{-5}$$

2. **حالة الجاهزية التشفيرية (`Cryptographic Readiness Predicate`):**
   لا تتحول نقطة `/readyz` من `503` إلى `200` إلا عند تحقق سلامة البصمة واجتياز تمريرة الإحماء معاً:

$$\text{Ready} = \mathbb{I}\!\left[\text{SHA256}(\text{file}_{\text{onnx}}) = h_{\text{manifest}}\right] \land \mathbb{I}\!\left[\text{WarmupOK}\right]$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فشل `docker build` بسبب ملف مفقود** | `COPY failed: file not found: requirements.txt` | الإبقاء على `Dockerfile` قديم يشير إلى ملف غير موجود في الحزمة | توحيد التبعيات داخل `starter/pyproject.toml` واستخدام `uv sync --no-dev` في مرحلة البناء |
| **2. توقّف فجائي عند إيقاف الحاوية** | إنهاء `SIGKILL` بعد `10s` وانقطاع طلبات جارية | كتابة `CMD` بصيغة `shell` فتستحوذ `/bin/sh` على `PID 1` وتحجب `SIGTERM` | استخدام صيغة `exec` الصريحة: `CMD ["uvicorn", "model_api:app", ...]` |
| **3. حاوية تبدو سليمة رغم تلف النموذج** | عودة `healthy` من `Docker` مع أخطاء `500` للمستخدمين | فحص `HEALTHCHECK` وهمي أو فحص `/healthz` بدلاً من `/readyz` | توجيه `HEALTHCHECK` و`compose.yaml` لفحص `http://127.0.0.1:8000/readyz` فعلياً |
| **4. قبول منطقة غير مصرح بها في الاستدلال** | سلوك غير متوقع عند وصول قيمة `region` جديدة | الاعتماد على تحقق نوع `str` فقط في `Pydantic` دون عقد `Pandera` | التحقق من دفعة الاستدلال عبر `validate_inference_dataframe()` وإرجاع `422` فوراً |

---

## بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة كاملة قابلة للتنفيذ والاختبار والبناء:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وأوامر البناء.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة ومجموعات `PEP 735`.
- [`starter/model_api_pkg/`](starter/model_api_pkg/__init__.py) — الوحدات المعمارية (`schemas.py`، `contracts.py`، `training.py`، `app.py`).
- [`starter/train_export_onnx.py`](starter/train_export_onnx.py) و[`starter/model_api.py`](starter/model_api.py) — نقطتا التدريب/التصدير وتشغيل الخدمة.
- [`starter/Dockerfile`](starter/Dockerfile) و[`starter/.dockerignore`](starter/.dockerignore) و[`starter/compose.yaml`](starter/compose.yaml) — ملفات الحاوية الإنتاجية.

```bash
# التحقق الفوري من الخدمة ومدقّق الحاوية
PYTHONDONTWRITEBYTECODE=1 python3 starter/model_api.py

# تشغيل حزمة اختبارات القبول (16 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **عقود `Pandera` والتصدير إلى `ONNX` والتكافؤ** | 25% | رفض البيانات الفاسدة، حتمية البذرة، وتطابق `sklearn`/`ORT` ضمن `atol=1e-5` |
| **خدمة `FastAPI` وفصل `/healthz` و`/readyz` والتشفير** | 30% | رفض الأوزان المتلاعب ببصمتها (`503`)، رفض المدخلات غير الصالحة (`422`)، وتفويض `asyncio.to_thread` |
| **هندسة وأمان `Dockerfile` و`.dockerignore` و`compose.yaml`** | 30% | بناء متعدد المراحل عبر `uv`، مستخدم `UID 10001`، أمر `exec CMD`، فحص `/readyz` حقيقي، و`read_only: true` |
| **الرصد عبر `Prometheus` والاختبارات والتوثيق** | 15% | سجل `CollectorRegistry` معزول على `/metrics`، اجتياز `16` اختباراً، وتوثيق واضح لمعرض الأعمال |

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Microsoft Learn — GitHub Foundations (GH-900)](https://learn.microsoft.com/en-us/credentials/certifications/github-foundations/) — الشهادة المقترحة لإثبات إتقان `Git` و`GitHub` والتعاون الهندسي بعد المستوى المبتدئ.
- [FastAPI Official Docs — FastAPI in Containers (Docker)](https://fastapi.tiangolo.com/deployment/docker/) — الدليل الرسمي لتغليف وتشغيل خدمات `FastAPI` داخل حاويات `Docker`.
- [uv Official Guide — Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) — أفضل ممارسات البناء متعدد المراحل وذاكرة التخزين المؤقت `BuildKit` مع `uv`.
- [Docker Docs — Compose Specification Reference](https://docs.docker.com/reference/compose-file/) — المرجع المعياري لملفات `compose.yaml` وفحوص الجاهزية وتقييد الموارد.
- [ONNX Runtime — Python API Documentation](https://onnxruntime.ai/docs/api/python/api_summary.html) — تشغيل جلسات الاستدلال الحتمية على المعالج المركزي داخل الحاويات.

---

## قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع `16` اختباراً في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] التحقق من بناء الحاوية وتشغيل `docker compose up --build` وفحص `/readyz` و`/metrics` محلياً عند توفر `Docker`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)
