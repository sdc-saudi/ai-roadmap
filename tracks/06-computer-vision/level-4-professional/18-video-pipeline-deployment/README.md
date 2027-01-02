[المحطة السابقة: قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md)

---

# المحطة 18 — `Video pipeline deployment` | نشر خطوط الفيديو الحية وإدارة الضغط الخلفي وخدمة `FastAPI` بالقياس الحي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/18-video-pipeline-deployment/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` أو `Local Docker` مع بث إطارات `OpenCV` وخدمة `FastAPI ASGI` وقياسات `Prometheus` و`OpenTelemetry` وتشغيل غير متصل بالكامل) |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` معمارية المخزن الحلقي المحدود وسياسات الضغط الخلفي وعقود خدمة الرؤية والمراقبة + `65 د` مختبر معالجة إطارات `cv2` المضغوطة ومقارنة `unbounded_fifo` و`drop_oldest` و`drop_newest` وبناء خدمة `FastAPI` مع تطبيع `EXIF` ومقاييس `Prometheus` وتتبع `OpenTelemetry` عبر `httpx.ASGITransport` + `40 د` تحدي المتعلّم `# TODO` لبناء مخزن حلقي مع إنذار ارتفاع السقوط + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 17 — قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/bounded_video_pipeline.py`](examples/bounded_video_pipeline.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_video_pipeline_deployment_checkpoint.py`](tests/test_video_pipeline_deployment_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لعمليات تغليف الحاويات و`Docker` وإدارة عنقود `Kubernetes` راجع المسار المتخصص في [`08-mlops-deployment`](../../../08-mlops-deployment/README.md) (تحديداً [المحطة 04 — أساسيات `Docker`](../../../08-mlops-deployment/level-1-beginner/04-docker-fundamentals/README.md) و[المحطة 10b — `Kubernetes` لتعلّم الآلة](../../../08-mlops-deployment/level-2-intermediate/10b-iac-and-kubernetes-for-ml/README.md))؛ أما هنا فنركز حصراً على **التحديات الخاصة بنشر خطوط الفيديو الحية وواجهات الاستدلال البصري (`Vision Serving`)**:
1. **امتصاص الضغط الخلفي في بث الفيديو الحي (`Bounded Ring-Buffer Backpressure`):** عندما تبث كاميرا صناعية بمعدل `50 FPS` (إطار كل `20 ms`) بينما يعالج عامل الرؤية إطاراً كل `32 ms` (`31.25 FPS`)، يؤدي الرتل غير المحدود (`Unbounded FIFO`) إلى تراكم الذاكرة وتضخم الكمون (`p95 > 440 ms`) حتى انهيار الخدمة بنفاد الذاكرة (`OOM`). ونبرهن عملياً على إطارات `cv2` حقيقية مضغوطة بصيغة `JPEG` كيف تثبّت سياسة **إسقاط الأقدم (`Drop-Oldest`)** بعمق `2` إطار الكمون عند `68 ms` وتتفوق على **إسقاط الأحدث (`Drop-Newest`: `92 ms`)** في حداثة الإطارات المعالجة (`Freshness Gap = 0.88` مقابل `1.88` إطار).
2. **خدمة `FastAPI` بصرية خالية من الانحراف مع `Prometheus` و`OpenTelemetry`:** نبني خدمة `ASGI` حقيقية (`/healthz` و`/readyz` و`/v1/frame/inspect` و`/metrics`) مختبرة دون اتصال عبر **`httpx.AsyncClient(transport=httpx.ASGITransport(app=app))`**. تفك الخدمة ضغط الصور عبر **`Pillow`** وتصحّح دوران الكاميرات والهواتف تلقائياً عبر **`ImageOps.exif_transpose`**، وتتحقق من العقود باستخدام **`Pydantic v2`**، وتصدّر عدادات السقوط وهيستوغرامات الكمون عبر **`prometheus_client`** (بسجل **`CollectorRegistry`** معزول)، وتسجل مسارات **`OpenTelemetry`** (`vision.decode -> vision.preprocess -> vision.infer -> vision.postprocess`) عبر **`InMemorySpanExporter`**.

### مصفوفة القرار الهندسي (أواخر 2026): معمارية بث الفيديو وواجهات الرؤية

| حالة تشغيل خط الفيديو | التصميم الموصى به (2026) | المقياس الكمي الحاكم | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **بث كاميرا حي للأمن أو القيادة (`Real-Time`)** | **مخزن حلقي محدود `maxsize=1..2` بسياسة `Drop-Oldest`** | `p95 End-to-End Lag` وفجوة الحداثة (`Freshness Gap`) | استخدام رتل غير محدود يراكم لقطات قديمة ويستنزف الرام |
| **أرشفة جنائية أو فحص دفعات غير فورية** | **رتل متدفق مع إشارة تباطؤ للمنتج (`Backpressure` / `Kafka`)** | اكتمال الإطارات (`0%` فقدان) ومعدل المعالجة الدفعي | إسقاط إطارات حرجة دون تسجيل عداد `vision_frames_dropped_total` |
| **خدمة فحص صور من هواتف وكاميرات متنوعة** | **`FastAPI` + `Pillow ImageOps.exif_transpose` + `Pydantic v2`** | ثبات الأبعاد بعد تصحيح `EXIF` ورفض المدخلات التالفة برمز `HTTP 400` | افتراض أن كل صورة `JPEG` تصل بالاتجاه العمودي الصحيح دون قراءة `EXIF` |
| **مراقبة الكمون وتفكيك الأعطال في الإنتاج** | **`Prometheus` (عدادات وهيستوغرامات) + `OpenTelemetry` (تتبع المراحل)** | نسب `p95/p99` لكل مرحلة ومعدل سقوط الإطارات عبر `/metrics` | الاكتفاء بطباعة `print()` دون تتبع زمن فك الضغط مقابل الاستدلال |

> **لماذا نعزل سجل `CollectorRegistry()` في خدمة `Prometheus` داخل مصنع التطبيق؟**
> استخدام السجل العام الافتراضي (`REGISTRY`) يؤدي إلى تضارب الأسماء (`Duplicated timeseries`) عند إنشاء أكثر من نسخة للتطبيق داخل اختبارات `pytest` المتوازية أو عند إعادة التهيئة الساخنة؛ بينما عزل `CollectorRegistry()` يضمن نظافة تامة وتكراراً حتمياً في الاختبارات والإنتاج.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CAM["بث كاميرا OpenCV 50 FPS"] --> RING["مخزن حلقي محدود Drop-Oldest"]
    RING -- "امتلاء" --> DROP["إسقاط الأقدم + عداد Prometheus"]
    RING --> API["خدمة FastAPI + EXIF Transpose"]
    API --> OTEL["تتبع OpenTelemetry: decode / preprocess / infer / postprocess"]
    OTEL --> MET["تصدير مقاييس /metrics"]
```

### 1. معدل سقوط الإطارات النظري عند التشبّع

عند معدل وصول كاميرا $\lambda$ (إطار/ثانية) ومعدل خدمة العامل $\mu = 1 / T_{\text{worker}}$ (إطار/ثانية)، فإن نسبة الإسقاط الحتمية عند الازدحام ($\lambda > \mu$) وسقف الكمون في المخزن المحدود بسعة $Q_{\max}$ هما:

$$\text{DropRate} = \max\!\left(0,\; 1 - \frac{\mu}{\lambda}\right), \qquad \text{Lag}_{\max}^{\text{bounded}} \le (Q_{\max} + 1) \cdot T_{\text{worker}}$$

عند $\lambda = 50\text{ FPS}$ و$\mu = 31.25\text{ FPS}$ تبلغ نسبة الإسقاط نحو $37.5\%$ بينما ينخفض كمون `p95` من `440 ms` في الرتل غير المحدود إلى `68 ms` فقط مع `Drop-Oldest`.

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تأخر التنبيهات عدة ثوانٍ ثم تعطل الحاوية (`OOMKilled`)** | ارتفاع مستمر في الذاكرة وزمن الكمون مع بقاء `CPU` مشغولاً | رتل إطارات غير محدود بين قارئ الكاميرا ونموذج الاستدلال | فرض مخزن حلقي `maxsize=2` بسياسة `Drop-Oldest` وتنبيه عند ارتفاع السقوط |
| **2. انقلاب صور الهواتف والكاميرات بزاوية `90°`** | تدهور دقة الكشف على صور الهواتف رغم وضوحها بالعين | تجاهل وسم `EXIF Orientation` (مثل القيمة `6`) أثناء فك الضغط | تطبيق `ImageOps.exif_transpose()` فور فتح الصورة عبر `Pillow` |
| **3. عمى تشغيلي عند بطء واجهة `/v1/frame/inspect`** | ارتفاع كمون الطلبات دون معرفة هل السبب فك `JPEG` أم الشبكة | غياب مقاطع تتبع `OpenTelemetry` وهيستوغرامات المراحل | إحاطة مراحل `decode` و`preprocess` و`infer` و`postprocess` بمقاطع `OTel` و`Histogram` |
| **4. سقوط الاختبارات بسبب أزمنة ساعة حائط هشة** | نجاح الاختبار منفرداً وفشله تحت ضغط `pytest -n auto` | مقارنة أزمنة تنفيذ حقيقية بعتبات ضيقة (`< 20 ms`) تحت ضغط المعالج | فصل ساعة محاكاة الرتل الحتمية عن زمن التنفيذ الفعلي والتحقق من النسب والعلاقات |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: منحنى الكمون الطرفي بين `Unbounded FIFO` و`Drop-Oldest` و`Drop-Newest`، وشلال مقاطع **`OpenTelemetry`** للمراحل الأربع المستخرج فعلياً من `InMemorySpanExporter`، ومنحنى تشبّع الإنتاجية ونسبة الإسقاط مقابل `FPS` الكاميرا، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/bounded_video_pipeline.py --out /tmp/sdc_t06_s18.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_video_pipeline_deployment_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [NVIDIA DeepStream SDK — Pipeline Architecture](https://docs.nvidia.com/metropolis/deepstream/dev-guide/) — المرجع الصناعي لتصميم خطوط معالجة الفيديو متعددة التدفقات وإدارة الأرتال.
- [FastAPI Official Docs — Async Tests & `ASGITransport`](https://fastapi.tiangolo.com/advanced/async-tests/) — التوثيق الرسمي لاختبار خدمات `FastAPI` غير المتزامنة محلياً عبر `httpx.ASGITransport`.
- [OpenTelemetry Python — Instrumentation & Tracing SDK](https://opentelemetry.io/docs/languages/python/instrumentation/) — الدليل الرسمي لإنشاء مقاطع التتبع الموزّعة (`Spans`) وتصديرها في بايثون.
- [Prometheus Python Client — Metrics & Custom `CollectorRegistry`](https://prometheus.github.io/client_python/) — التوثيق الرسمي لبناء العدادات والهيستوغرامات والسجلات المعزولة.
- [Pillow Official Docs — `ImageOps.exif_transpose`](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html) — المرجع الرسمي لتصحيح اتجاه الصور تلقائياً وفق بيانات `EXIF`.

### شروحات فيديو مختارة (YouTube)
- [MasterLAB Systems — Monitor Python FastAPI in Real-Time with Prometheus & Grafana](https://www.youtube.com/watch?v=tskCWURmPDo) *(EN — شرح عملي متكامل لتصدير مقاييس `Prometheus` ومراقبة خدمات `FastAPI` في الوقت الحقيقي)*.
- [Eric Roby — OpenTelemetry FastAPI Tutorial: Get GREAT App Performance NOW!](https://www.youtube.com/watch?v=m28TTogdcbk) *(EN — تطبيق عملي لتتبع مراحل خدمات `FastAPI` عبر `OpenTelemetry` وتشخيص الكمون)*.
- [Ridwanray — Build a Video Streaming Service using FastAPI and Generators](https://www.youtube.com/watch?v=eJnz12Mw6yk) *(EN — بناء خدمة بث فيديو عملية عبر `FastAPI` وإدارة تدفق الإطارات)*.

---

[المحطة السابقة: قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md)
