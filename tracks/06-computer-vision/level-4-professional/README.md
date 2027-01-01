[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** الرؤية الحاسوبية (`Computer Vision`) · **المحطات:** `16` – `20` · **المشروع الختامي:** [`project-real-time-vision-application`](project-real-time-vision-application/README.md)

ينقل هذا المستوى أنظمة الرؤية الحاسوبية من المختبر إلى **الإنتاج الحقيقي على الأجهزة الطرفية والخوادم**: تصدير نماذج `ONNX` وتكميم `ONNX Runtime INT8` وإزالة انحراف التجهيز (`Baked Preprocessing Graph`)، والتنميط الفعلي عبر `torch.profiler` ونموذج `Roofline` والاستدلال المقسّم `SAHI` للأهداف الدقيقة، ونشر خطوط الفيديو الحية بالمخزن الحلقي `Drop-Oldest` وخدمة `FastAPI` المزوّدة بقياسات `Prometheus` وتتبع `OpenTelemetry`، وحوكمة الخصوصية وطمس البيانات الحيوية (`PDPL`)، وأخيراً بناء نظام رؤية متكامل جاهز للإنتاج.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16** | [الاستدلال على الأجهزة الطرفية وتكميم `ONNX INT8` وإزالة انحراف التجهيز — **Edge inference and optimization**](16-edge-inference-and-optimization/README.md) | Colab Notebook | [`edge_conv_int8_optimizer.py`](16-edge-inference-and-optimization/examples/edge_conv_int8_optimizer.py) |
| **17** | [التنميط الفعلي عبر `torch.profiler` ونموذج `Roofline` و`SAHI` — **Real-time performance profiling**](17-real-time-performance-profiling/README.md) | Colab Notebook | [`vision_latency_profiler.py`](17-real-time-performance-profiling/examples/vision_latency_profiler.py) |
| **18** | [نشر خطوط الفيديو الحية والضغط الخلفي وخدمة `FastAPI` بالقياس الحي — **Video pipeline deployment**](18-video-pipeline-deployment/README.md) | Colab Notebook | [`bounded_video_pipeline.py`](18-video-pipeline-deployment/examples/bounded_video_pipeline.py) |
| **19** | [الخصوصية وسلامة أنظمة الرؤية (`PDPL` و`De-Pixelation` و`C2PA` و`EU AI Act`) — **Privacy and vision safety**](19-privacy-and-vision-safety/README.md) | Case Study Worksheet | [`worksheet.md`](19-privacy-and-vision-safety/worksheet.md) · [`vision_privacy_auditor.py`](19-privacy-and-vision-safety/examples/vision_privacy_auditor.py) |
| **20** | [نظام رؤية حاسوبية جاهز للإنتاج (`SAHI ONNX` و`PDPL` و`PSI Drift` و`FastAPI`) — **Production vision system**](20-production-vision-system/README.md) | Colab Notebook | [`production_vision_system.py`](20-production-vision-system/examples/production_vision_system.py) |
| **المشروع** | [**مشروع التخرّج للمستوى المحترف: منصة رؤية حاسوبية إنتاجية فورية — Real-time vision application**](project-real-time-vision-application/README.md) | Capstone Project | [`starter/pyproject.toml`](project-real-time-vision-application/starter/pyproject.toml) · [`starter/Dockerfile`](project-real-time-vision-application/starter/Dockerfile) · [`sdc_t06_p4_vision_platform/`](project-real-time-vision-application/starter/sdc_t06_p4_vision_platform/__init__.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16](16-edge-inference-and-optimization/README.md)
