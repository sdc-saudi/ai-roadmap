[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [المحطة السابقة: نظام رؤية حاسوبية جاهز للإنتاج](../20-production-vision-system/README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع التخرّج للمستوى المحترف — `Real-time vision application` | منصة رؤية حاسوبية إنتاجية فورية (`SafeTensors` و`SAHI ONNX` و`PDPL` و`FastAPI`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`06-computer-vision`) — مشروع التخرّج للمستوى المحترف (`Level 4 Graduation Capstone`) |
| **الوقت الواقعي** | **1050 دقيقة (`17.5 ساعة`)** (`240 د` استيعاب `Pillow EXIF` وتدريب كاشف `GroupNorm` وتوثيق `SafeTensors SHA-256` والتصدير إلى `ONNX Runtime` مع الاستدلال المقسّم `SAHI + batched_nms` + `240 د` طمس الوجوه واللوحات غير العكوس `OpenCV PDPL` ومراقب انجراف `Laplacian / PSI` وتوقيع المصدر `C2PA` + `300 د` المخزن الحلقي المحدود `drop_oldest` وخدمة `FastAPI ASGI` وتتبع `OpenTelemetry` ومقاييس `Prometheus` + `270 د` بناء `Dockerfile` متعدد المراحل عبر `uv` وبوابة `CLI` واختبارات `pytest`) |
| **بيئة التشغيل** | حاوية `Docker` محلية خالية من واجهات العرض الرسومية (`pytorch-cpu` + `opencv-python-headless`) عبر `uv` أو تشغيل محلي حتمي عبر الحزمة المعيارية [`starter/pyproject.toml`](starter/pyproject.toml) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المحترف (`16` و`17` و`18` و`19` و`20`) |
| **الحزم الفعلية** | `torch>=2.5` و`torchvision>=0.20` و`onnxruntime>=1.19` و`safetensors>=0.4` و`opencv-python-headless>=4.10` و`pillow>=10.4` و`fastapi>=0.115` و`httpx>=0.27` و`opentelemetry-sdk>=1.28` و`prometheus-client>=0.21` و`pydantic>=2.9` |
| **الشهادة المقترحة** | [Advanced Portfolio + Specialized Vision/Edge Certification](https://www.nvidia.com/en-us/learn/certification/) *(حالة الاعتماد: `portfolio_recommended` — راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/sdc_t06_p4_vision_platform/`](starter/sdc_t06_p4_vision_platform/__init__.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق مشروع التخرّج

يمثّل هذا المشروع التتويج النهائي لمسار **الرؤية الحاسوبية (`Computer Vision`)** بإجمالي `21` محطة و`4` مشاريع تطبيقية: الانتقال من دفاتر التجارب المنفردة إلى **منصة رؤية حاسوبية إنتاجية معيارية قابلة للتثبيت والتغليف الحاوي (`sdc_t06_p4_vision_platform`)** توحّد ركائز الهندسة البصرية الخمس ضمن بوابة إطلاق آلية صارمة (`Exit 0 / 1`):

1. **استيعاب خالٍ من الانحراف وتوثيق `SafeTensors` وتصدير `ONNX Runtime + SAHI` (`inference.py`):**
   - فك ضغط الصور وتصحيح دوران الكاميرا عبر **`Pillow` (`ImageOps.exif_transpose`)** قبل التحويل الموتري.
   - تدريب كاشف مكاني بطبقات **`nn.GroupNorm`** وحفظ أوزانه بصيغة **`safetensors.torch`** ببصمة **`SHA-256`** مع إثبات تطابق الاستعادة العددي **`< 1e-6`**.
   - التصدير عبر **`torch.onnx.export(..., dynamo=False)`** إلى جلسة **`onnxruntime.InferenceSession`** بتكافؤ **`< 1e-4`**، وتشغيل الاستدلال المقسّم المتراكب **`SAHI`** (`tile_size=64` و`overlap=0.25`) مع دمج الصناديق عبر الحدود بواسطة **`torchvision.ops.batched_nms`**.
2. **طمس الخصوصية غير العكوس `PDPL` ومراقب الانجراف وبيان `C2PA` (`privacy_drift.py`):**
   - كشف الوجوه ولوحات المركبات آلياً من البكسلات عبر **`OpenCV`** (`CLAHE + YCrCb + Blackhat Sobel-X`) وطمسها بضجيج عشوائي غير عكوس يتفوّق كمياً على بكسلة `8x8` أمام هجوم ارتباط القوالب.
   - مراقبة حدة التركيز عبر تباين **`cv2.Laplacian`** وانجراف الإضاءة عبر مؤشر **`PSI`** على هيستوغرام السطوع، وإصدار إيصال مصدر مشفّر متوافق مع **`C2PA`** يربط بصمة الإطار المطموس ببصمة أوزان النموذج ويكشف أي تلاعب بالبايتات.
3. **إدارة الضغط الخلفي وخدمة `FastAPI ASGI` وتتبع `OpenTelemetry` و`Prometheus` (`app.py` + `cli.py`):**
   - مخزن حلقي محدود السعة (`BoundedFrameRingBuffer` بسياسة `drop_oldest`) يكبح تراكم كمون `p95` مقارنةً بالرتل غير المحدود.
   - نقاط `/healthz` و`/readyz` و`POST /v1/inspect` و`/metrics` بعقود **`Pydantic v2`** صارمة (`extra="forbid"`)، ومقاطع **`opentelemetry-sdk`** خالية تماماً من أي بايتات صور خام، ومقاييس **`prometheus_client`** داخل سجل `CollectorRegistry` معزول.
4. **تغليف الإنتاج الآمن الخالي من واجهات العرض (`starter/Dockerfile`):**
   - بناء متعدد المراحل يعتمد **`uv`** وفهرس **`pytorch-cpu`** وحزمة **`opencv-python-headless`** (صفر مكتبات `GUI` أو `CUDA`) ومستخدماً غير جذري (`UID 10001`) وفحص صحة حقيقي على `/readyz` وتشغيل `uvicorn --factory`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **سلسلة إمداد الأوزان والاستدلال** | **حفظ مرجعي بصيغة `SafeTensors SHA-256` ثم تصدير `ONNX Runtime` مع تقسيم `SAHI` للأجسام الدقيقة** | انتقل إلى محرك `TensorRT FP16/INT8` عند النشر على بطاقات `NVIDIA Jetson / L4` كثيفة التدفقات | شحن ملفات `pickle` غير موثّقة أو تصغير المشاهد الواسعة مباشرةً دون تقسيم متراكب |
| **تغليف حاويات الرؤية (`Docker`)** | **صورة `slim` متعددة المراحل عبر `uv` مع `opencv-python-headless` ومستخدم `UID 10001`** | استخدم صورة قاعدة `CUDA Runtime` فقط عندما تتطلب الحاوية مسرّعاً رسومياً فعلياً | تثبيت `opencv-python` الكاملة التي تسحب مكتبات `X11/Qt` الضخمة أو تشغيل الخادم بصلاحيات `root` |
| **الخصوصية ومراقبة الكاميرات** | **طمس `PDPL` غير عكوس + إيصال `C2PA` + إنذار `Laplacian / PSI` داخل مسار الطلب** | أضف أرشفة مشفّرة منفصلة بصلاحيات قضائية مقيدة في الأنظمة الأمنية المرخّصة فقط | تسجيل بايتات الصور الخام في سمات `OpenTelemetry` أو الاكتفاء ببكسلة خفيفة قابلة للعكس |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    STR["بث الكاميرات + صور EXIF"] --> RING["مخزن حلقي محدود<br/>Bounded Drop-Oldest Ring"]
    RING --> INF["1. inference.py<br/>SafeTensors SHA-256 + ONNX Runtime<br/>SAHI Tiled Inference + batched_nms"]
    RING --> PRIV["2. privacy_drift.py<br/>طمس OpenCV PDPL غير عكوس<br/>Laplacian Blur + PSI + إيصال C2PA"]
    INF --> ASGI["3. app.py FastAPI ASGI<br/>/healthz · /readyz · /v1/inspect · /metrics<br/>OpenTelemetry + Prometheus"]
    PRIV --> ASGI
    ASGI --> GATE["4. cli.py + Dockerfile<br/>تقرير Pydantic v2 JSON<br/>Exit 0 APPROVED / Exit 1 BLOCKED"]
```

### المعادلات الحاكمة للتكافؤ والضغط الخلفي وبوابة الإطلاق

1. **شروط التكافؤ الصارمة للاستعادة من `SafeTensors` والتنفيذ عبر `ONNX Runtime`:**

$$\Delta_{\text{SafeTensors}} = \max_{x}\left\|f_{\theta}(x) - f_{\hat{\theta}_{\text{ST}}}(x)\right\|_{\infty} < 10^{-6}, \qquad \Delta_{\text{ONNX}} = \max_{x}\left\|f_{\theta}(x) - f_{\text{ORT}}(x)\right\|_{\infty} < 10^{-4}$$

2. **بوابة الاعتماد المركّبة للمنصة (`L4 Vision Platform Gate`):**

$$\text{APPROVED} \iff \bigl(\Delta_{\text{SafeTensors}} < 10^{-6}\bigr) \land \bigl(\Delta_{\text{ONNX}} < 10^{-4}\bigr) \land \bigl(\text{Recall}_{\text{SAHI}} \ge 0.85\bigr) \land \bigl(\text{PII}_{\text{OTel}} = 0\bigr) \land \bigl(\text{C2PA}_{\text{valid}} \land \neg\text{C2PA}_{\text{tampered}}\bigr)$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة في البوابة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فشل إقلاع الحاوية بخطأ `libGL.so.1: cannot open shared object`** | تعطل استيراد `cv2` داخل حاوية `python:3.12-slim` | الاعتماد على حزمة `opencv-python` المكتبية بدلاً من النسخة الخادمة | تثبيت `opencv-python-headless` حصراً داخل [`starter/pyproject.toml`](starter/pyproject.toml) |
| **2. تضخم حجم الحاوية عدة غيغابايت في بيئة `CPU`** | سحب عجلات `nvidia-cuda-*` الافتراضية من `PyPI` أثناء البناء | تثبيت `torch` دون تحديد فهرس عجلات المعالج المركزي | تمرير `--extra-index-url https://download.pytorch.org/whl/cpu` لمدير الحزم `uv` |
| **3. تسرب بيانات الصور في منظومة التتبع الموزّع** | فشل فحص `zero_pii_in_otel_spans` وتضخم ذاكرة المصدّر | وضع السلسلة `image_b64` داخل سمات مقطع `OpenTelemetry` | الاكتفاء بتسجيل الأبعاد وعدد المناطق المطموسة وبصمة `SHA-256` للإطار المطموس |
| **4. تراكم تأخير البث عدة ثوانٍ عند ازدحام الكاميرات** | ارتفاع `p95_lag_ms` خطياً مع الزمن حتى نفاد الذاكرة | غياب حد السعة الأقصى على رتل استقبال الإطارات | تفعيل `BoundedFrameRingBuffer(capacity=2)` بسياسة `drop_oldest` ومراقبة عداد الإسقاط |

---

## 4. بنية الحزمة والتشغيل المحلي والتحقق الشامل (`starter/` + `tests/`)

يوفر مجلد [`starter/`](starter/) حزمة بايثون إنتاجية معيارية قابلة للتثبيت والتغليف:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وبناء الحاوية.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف حزمة `sdc-t06-p4-vision-platform` والأمر الطرفي `sdc-vision-platform-gate`.
- [`starter/Dockerfile`](starter/Dockerfile) — بناء `uv` متعدد المراحل بمستخدم غير جذري `10001` وفحص `/readyz`.
- [`starter/sdc_t06_p4_vision_platform/schemas.py`](starter/sdc_t06_p4_vision_platform/schemas.py) — عقود `Pydantic v2` الصارمة.
- [`starter/sdc_t06_p4_vision_platform/inference.py`](starter/sdc_t06_p4_vision_platform/inference.py) — استيعاب `EXIF` وتوثيق `SafeTensors` وتصدير `ONNX Runtime` واستدلال `SAHI + batched_nms`.
- [`starter/sdc_t06_p4_vision_platform/privacy_drift.py`](starter/sdc_t06_p4_vision_platform/privacy_drift.py) — طمس `OpenCV PDPL` غير العكوس ومراقب `Laplacian / PSI` وتوقيع `C2PA`.
- [`starter/sdc_t06_p4_vision_platform/app.py`](starter/sdc_t06_p4_vision_platform/app.py) — المخزن الحلقي `drop_oldest` وخدمة `FastAPI` وتتبع `OpenTelemetry` و`Prometheus`.
- [`starter/sdc_t06_p4_vision_platform/cli.py`](starter/sdc_t06_p4_vision_platform/cli.py) — مقيم وبوابة الإطلاق الطرفية (`exit 0` للقبول و`exit 1` للرفض).

```bash
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 -m sdc_t06_p4_vision_platform.cli --artifact-dir /tmp/sdc_t06_p4_artifacts --out-json /tmp/sdc_t06_p4_gate.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | مؤشر القبول الآلي |
| :--- | :---: | :--- |
| **توثيق `SafeTensors` وتكافؤ `ONNX Runtime` واستدلال `SAHI`** | 25% | بصمات `SHA-256` صالحة وتطابق `< 1e-6` و`< 1e-4` واستدعاء `SAHI >= 0.85` يتفوّق على السحق الكامل |
| **طمس `PDPL` غير العكوس ومراقب `Laplacian / PSI` وبيان `C2PA`** | 25% | طمس آلي غير عكوس ورصد التغبّش وانجراف الإضاءة وكشف أي تعديل في بايتات إيصال `C2PA` |
| **المخزن الحلقي `drop_oldest` وخدمة `FastAPI` و`OTel` و`Prometheus`** | 25% | كبح كمون `p95` وتصحيح `EXIF=6` وصفر تسرب `PII` في المقاطع وتصدير مقاييس `/metrics` |
| **تصلّب `Dockerfile` وبوابة `CLI` واختبارات `pytest`** | 25% | حاوية `uv` متعددة المراحل بحزمة `opencv-python-headless` ومستخدم `10001` وخروج `0 / 1` في `< 4` ثوانٍ |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Astral `uv` — Production Docker Integration Guide](https://docs.astral.sh/uv/guides/integration/docker/) — الدليل الرسمي لبناء صور `Docker` متعددة المراحل وسريعة الحسم باستخدام `uv`.
- [ONNX Runtime — Python Inference & Deployment Guide](https://onnxruntime.ai/docs/get-started/with-python.html) — التوثيق الرسمي لتشغيل جلسات الاستدلال وضبط خيوط المعالج في الحاويات الإنتاجية.
- [Hugging Face — SafeTensors Documentation](https://huggingface.co/docs/safetensors/index) — المعيار الآمن لتخزين واستعادة أوزان النماذج دون ثغرات `pickle`.
- [FastAPI — Async Tests with `httpx.ASGITransport`](https://fastapi.tiangolo.com/advanced/async-tests/) — المرجع الرسمي لاختبار تطبيقات `FastAPI` غير المتزامنة داخل الذاكرة.
- [C2PA — Content Provenance and Authenticity Specification v2.1](https://c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html) — المواصفة القياسية لتوثيق مصدر الوسائط البصرية والتحقق من عدم التلاعب بها.

---

## 7. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار الرؤية الحاسوبية (`06-computer-vision`)** بالكامل (`21` محطة + `4` مشاريع ختامية)! يمكنك توثيق إنجازك في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومواصلة التقدّم للأمام في المسارين التاليين ضمن خارطة الطريق:
- [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md) — التوسع في خطوط `CI/CD` ومنصات تقديم النماذج الموزّعة ومراقبة الانجراف وحوكمة الإنتاج على نطاق المؤسسة.
- [**المسار 05 — الوكلاء الأذكياء (`Agentic AI`)**](../../../05-agentic-ai/README.md) — دمج أدوات الرؤية الحاسوبية ونماذج الرؤية واللغة ضمن منظومات وكيلة متعددة الخطوات ومحمية ببروتوكول `MCP` وسجلات التدقيق.

---

[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md)
