[المحطة السابقة: الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-real-time-vision-application/README.md)

---

# المحطة 20 — `Production vision system` | نظام رؤية حاسوبية جاهز للإنتاج (`SAHI ONNX` و`PDPL` و`PSI Drift` و`FastAPI ASGI`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/20-production-vision-system/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` أو `Local Docker` مع استيعاب `Pillow EXIF` واستدلال `ONNX Runtime + SAHI` وطمس `OpenCV PDPL` ومراقبة انجراف `Laplacian / PSI` وخدمة `FastAPI` بقياسات `OpenTelemetry` و`Prometheus`) |
| **الوقت الواقعي** | **180 دقيقة** (`30 د` معمارية توحيد خط الرؤية الإنتاجي وتفادي انحراف التجهيز وتلاشي الأجسام الدقيقة + `75 د` بناء خدمة `FastAPI` تجمع `ImageOps.exif_transpose` و`torch.onnx.export` و`SAHI + batched_nms` والطمس غير العكوس ومراقب الانجراف البصري + `50 د` تحدي المتعلّم `# TODO` لبوابة الإطلاق التدريجي `Canary` + `25 د` بوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 19 — الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md) |
| **الحزم الفعلية** | `torch>=2.5` و`torchvision>=0.20` و`onnxruntime>=1.19` و`opencv-python-headless>=4.10` و`pillow>=10.4` و`fastapi>=0.115` و`httpx>=0.27` و`opentelemetry-sdk>=1.28` و`prometheus-client>=0.21` و`pydantic>=2.9` و`matplotlib>=3.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_vision_system.py`](examples/production_vision_system.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_production_vision_system_checkpoint.py`](tests/test_production_vision_system_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل معظم نماذج الرؤية الحاسوبية بعد نشرها في الإنتاج ليس بسبب ضعف بنية الشبكة العصبية؛ بل بسبب **انكسار التكامل بين المراحل الخمس المحيطة بالنموذج**: وصول صور مقلوبة بوسم `EXIF Orientation` من كاميرات الفحص الميدانية، وضياع الأجسام الصغيرة عند سحق المشهد العريض `160x160` مباشرةً إلى مدخل `64x64`، وتسرب وجوه العمال ولوحات المركبات لغياب الطمس الآلي المدمج، والصمت التام عند تغبّش عدسة الكاميرا بالغبار أو تغيّر الإضاءة الليلية.

توحد هذه المحطة الختامية جميع ركائز المستوى المحترف (`16` إلى `19`) داخل منظومة خدمة رؤية إنتاجية واحدة في [`examples/production_vision_system.py`](examples/production_vision_system.py):
1. **استيعاب خالٍ من الانحراف (`Skew-Free EXIF RGB Ingestion`):** فك ضغط الصور عبر **`Pillow`** وتصحيح اتجاه الكاميرا تلقائياً عبر **`ImageOps.exif_transpose`** قبل أي معالجة موترية.
2. **استدلال مكاني مقسّم متراكب (`SAHI + ONNX Runtime + batched_nms`):** تدريب كاشف مكاني بطبقات **`GroupNorm`** وتصديره عبر **`torch.onnx.export(..., dynamo=False)`** وتشغيله عبر **`onnxruntime.InferenceSession`** بتكافؤ عددي `< 1e-4` على نوافذ متراكبة `64x64` (`overlap=0.25`) مع دمج الصناديق عبر الحدود بواسطة **`torchvision.ops.batched_nms`**.
3. **طمس خصوصية `PDPL` آلي غير عكوس (`Automated OpenCV Redaction`):** كشف الوجوه ولوحات المركبات من البكسلات مباشرة عبر `OpenCV` (`CLAHE + YCrCb + Blackhat Sobel-X`) وطمسها بضجيج عشوائي غير عكوس قبل أي تصدير أو عرض.
4. **مراقب جودة البصريات وانجراف الإضاءة (`Laplacian Blur & Illumination PSI`):** حساب تباين مؤثّر لابلاس $\operatorname{Var}(\nabla^2 I)$ لكشف فقدان التركيز البؤري ومؤشر استقرار المجتمع **`PSI`** على هيستوغرام السطوع لكشف التحوّل الليلي أو الوهج.
5. **خدمة `FastAPI ASGI` مراقَبة بالكامل (`OpenTelemetry + Prometheus`):** واجهات `/healthz` و`/readyz` و`/v1/inspect` و`/metrics` مختبرة دون اتصال عبر **`httpx.ASGITransport`** (مع مشغّل `_run_coro_sync` المتوافق مع حلقات أحداث `Jupyter / Colab`) ومزوّدة بمقاطع **`opentelemetry-sdk`** وسجل **`CollectorRegistry`** معزول.

### مصفوفة القرار الهندسي (أواخر 2026): منظومات الرؤية الحاسوبية الإنتاجية

| طبقة المنظومة الإنتاجية | التصميم الموصى به (2026) | المقياس الكمي الحاكم | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **استيعاب الصور وتوحيد الألوان** | **`Pillow ImageOps.exif_transpose` + تحويل صريح إلى `RGB`** | تطابق الأبعاد بعد تدوير `EXIF=6` وصفر أخطاء ترتيب قنوات `BGR/RGB` | تمرير بايتات `JPEG` الخام إلى `cv2.imdecode` دون تصحيح `EXIF` أو عكس القنوات |
| **كشف الأجسام الصغيرة في المشاهد الواسعة** | **تقسيم متراكب `SAHI` فوق `ONNX Runtime` + دمج `batched_nms`** | استدعاء الأجسام الصغيرة (`SAHI Recall >= 0.85` مقابل انهيار السحق الكامل) | تصغير المشهد الواسع دفعة واحدة إلى `64x64` مما يمحو الأهداف الدقيقة |
| **حماية الخصوصية المدمجة (`PDPL`)** | **طمس `OpenCV` غير عكوس كمرحلة إلزامية داخل مسار `/v1/inspect`** | عدد المناطق المطموسة في كل إطار وعداد `vision_pdpl_redactions_total` | ترك طمس الوجوه واللوحات لمهمة خلفية لاحقة قد تتأخر أو تتعطل |
| **مراقبة صحة الكاميرا والانجراف البصري** | **تباين `cv2.Laplacian` للحدة + مؤشر `PSI` لهيستوغرام السطوع (`16` شريحة)** | إنذار فوري عند `Laplacian Var < 35` أو `PSI >= 0.25` عبر `/metrics` | انتظار شكاوى المستخدمين لاكتشاف اتساخ العدسة أو تعطل كشاف الإضاءة |

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    REQ["طلب FastAPI /v1/inspect<br/>صورة Base64 مع وسم EXIF"] --> ING["1. exif_ingest<br/>ImageOps.exif_transpose RGB"]
    ING --> SAHI["2. sahi_onnx_nms<br/>نوافذ ONNX Runtime متراكبة + batched_nms"]
    ING --> RED["3. pdpl_redact<br/>كشف وطمس OpenCV غير عكوس"]
    ING --> DRF["4. drift_monitor<br/>تباين Laplacian ومؤشر الإضاءة PSI"]
    SAHI --> TEL["تتبع OpenTelemetry + مقاييس Prometheus /metrics"]
    RED --> TEL
    DRF --> TEL
```

### 1. إسقاط صناديق الاستدلال المقسّم (`SAHI`) ودمجها عبر الحدود

لكل نافذة جزئية ذات إزاحة أصل $(x_0^{(m)}, y_0^{(m)})$ وأبعاد $T \times T$ بتراكب $\alpha \in [0, 1)$ وخطوة $S = \lfloor T(1 - \alpha) \rfloor$؛ تُسقَط الصناديق المكتشفة محلياً $\hat{b}_{\text{tile}} = (\tilde{x}_1, \tilde{y}_1, \tilde{x}_2, \tilde{y}_2)$ إلى إحداثيات المشهد الشامل قبل تطبيق `batched_nms`:

$$b_{\text{global}}^{(m)} = \left(\tilde{x}_1 + x_0^{(m)},\; \tilde{y}_1 + y_0^{(m)},\; \tilde{x}_2 + x_0^{(m)},\; \tilde{y}_2 + y_0^{(m)}\right)$$

### 2. كشف تغبّش العدسة بتباين لابلاس وانجراف الإضاءة بمؤشر `PSI`

يقيس مؤثّر لابلاس الطاقة عالية التردد للحواف، بينما يقيس `PSI` تباعد توزيع السطوع الحالي $p$ عن التوزيع المرجعي المعايَر $q$ عبر $B = 16$ شريحة:

$$\sigma_{\text{focus}}^2 = \operatorname{Var}\!\left(\frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}\right), \qquad \text{PSI}(p, q) = \sum_{b=1}^{B} (p_b - q_b)\,\ln\!\left(\frac{p_b + \varepsilon}{q_b + \varepsilon}\right)$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة في المراقبة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختفاء الأجسام الصغيرة عند حواف النوافذ** | هبوط الاستدعاء أو تقطّع الصندوق إلى نصفين متجاورين | تقسيم المشهد بدون تراكب (`overlap = 0.0`) وبدون دمج عالمي | تفعيل تراكب `overlap = 0.25` وتمرير كل الصناديق العالمية عبر `torchvision.ops.batched_nms` |
| **2. انهيار الكشف فجأة دون تغيّر أوزان النموذج** | هبوط `vision_laplacian_variance` دون `35` أو قفز `vision_illumination_psi >= 0.25` | تغبّش عدسة الكاميرا بالغبار أو انطفاء إضاءة الساحة الصناعية | ربط عداد `vision_visual_drift_alerts_total` بتنبيه صيانة الكاميرا وبوابة التراجع |
| **3. تعطل الدفتر عند اختبار `FastAPI` غير المتزامن** | خطأ `RuntimeError: asyncio.run() cannot be called from a running event loop` | استدعاء `asyncio.run` مباشرةً داخل حلقة `Jupyter / nbclient` النشطة | تغليف الاستدعاء بدالة `_run_coro_sync` المزوّدة بمجمّع `ThreadPoolExecutor(max_workers=1)` |
| **4. اختلاف تنبؤات `ONNX Runtime` عن `PyTorch`** | تجاوز الفرق العددي `1e-4` أو تذبذب التطبيع الدفعي | استخدام `BatchNorm` غير المستقر على الدفعات الصغيرة أو تصدير غير حتمي | بناء الكاشف بطبقات `nn.GroupNorm` والتحقق الآلي من تطابق `ONNX` قبل فتح `/readyz` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لاستكشاف مقارنة `SAHI` مقابل التصغير الكامل، وفحص استجابات `FastAPI ASGI` ومقاييس `Prometheus`، ومعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/production_vision_system.py --out /tmp/sdc_t06_s20.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_production_vision_system_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [ONNX Runtime — Python Inference & Deployment Guide](https://onnxruntime.ai/docs/get-started/with-python.html) — الدليل الرسمي لتشغيل جلسات الاستدلال عالية الكفاءة وضبط خيوط المعالج في بيئات الإنتاج.
- [Google — Rules of Machine Learning (Production ML Engineering)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد الهندسية المرجعية لفصل انحراف التدريب والخدمة ومراقبة الأنظمة الإنتاجية.
- [Akyon et al. — Slicing Aided Hyper Inference (`SAHI`) for Small Object Detection](https://arxiv.org/abs/2202.06934) — الورقة المرجعية للاستدلال المقسّم المتراكب ودمج الصناديق للأجسام الدقيقة.
- [FastAPI Official Docs — Async Tests & `ASGITransport`](https://fastapi.tiangolo.com/advanced/async-tests/) — التوثيق الرسمي لاختبار واجهات `FastAPI` غير المتزامنة محلياً عبر `httpx.ASGITransport`.
- [OpenTelemetry Python — Instrumentation & Tracing SDK](https://opentelemetry.io/docs/languages/python/instrumentation/) — الدليل الرسمي لتتبع مراحل خط الاستدلال وتصدير المقاطع الزمنية.

### شروحات فيديو مختارة (YouTube)
- [Deep knowledge — Real-Time Anomaly Detection with FastAPI and ONNX Runtime](https://www.youtube.com/watch?v=ko1LsZsyZlk) *(EN — بناء ونشر خدمة رؤية حاسوبية فورية تجمع `FastAPI` ومحرك `ONNX Runtime`)*.
- [AI Star Pick — ONNX Runtime: High-Performance Cross-Platform ML Inference Engine](https://www.youtube.com/watch?v=dxYDzroFv6Y) *(EN — شرح معمارية `ONNX Runtime` وتسريع الاستدلال عبر بيئات النشر المختلفة)*.
- [Evidently AI — What Is ML Monitoring and Observability?](https://www.youtube.com/watch?v=Wfphz6TUikM) *(EN — مبادئ مراقبة نماذج الإنتاج ورصد انجراف البيانات وتدهور الجودة التشغيلية)*.

---

[المحطة السابقة: الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-real-time-vision-application/README.md)
