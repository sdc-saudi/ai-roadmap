[المحطة السابقة: الاستدلال على الأجهزة الطرفية والتحسين](../16-edge-inference-and-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md)

---

# المحطة 17 — `Real-time performance profiling` | التنميط الفعلي عبر `torch.profiler` ونموذج `Roofline` والاستدلال المقسّم `SAHI`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/17-real-time-performance-profiling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع تنميط فعلي `torch.profiler` وكشف الأهداف الدقيقة عبر `SAHI` وتشغيل غير متصل بالكامل) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` معادلات نموذج `Roofline` والكثافة الحسابية ومقارنة توسّع `CNN` الخطي مع `ViT` التربيعي وهندسة `SAHI` + `50 د` مختبر التنميط الفعلي لمراحل التجهيز والاستدلال و`batched_nms` واستعادة الأهداف الدقيقة `10×10` عبر `SAHI` ومنحنى باريتو للتداخل مقابل الكمون + `30 د` تحدي المتعلّم `# TODO` لبناء مولّد شرائح `SAHI` المتداخلة + `15 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 16 — الاستدلال على الأجهزة الطرفية والتحسين](../16-edge-inference-and-optimization/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_latency_profiler.py`](examples/vision_latency_profiler.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_realtime_profiler_sahi_checkpoint.py`](tests/test_realtime_profiler_sahi_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تحقيق زمن استجابة فوري (`30–60 FPS`) في أنظمة الرؤية الحاسوبية لا يُقاس بتخمين أرقام عشوائية؛ بل يتطلب أداة قياس حقيقية تكشف أين تضيع كل ميكروثانية على العتاد الفعلي، وكيف نتعامل مع معضلة الدقة العالية مقابل الأهداف الدقيقة:
1. **التنميط المرحلي الفعلي (`torch.profiler`) ونموذج `Roofline` البصري:** عبر **`torch.profiler.profile(activities=[ProfilerActivity.CPU])`** مع وسوم **`record_function`** نقيس زمن التجهيز (`cv2.resize`) وزمن التمرير الأمامي للشبكة (`CNN` مقابل `ViT`) وزمن ما بعد المعالجة (`torchvision.ops.batched_nms`) عبر أربع دقات مكانية ($64^2 \to 256^2$). ونحسب تحليلياً عمليات **`FLOPs`** وحجم حركة الذاكرة (**`Bytes`**) و**الكثافة الحسابية (`Arithmetic Intensity`)** لنثبت كيف تتوسع شبكات `CNN` خطياً (`16.0×`) بينما تنفجر تكلفة الانتباه في `ViT` فوق خطياً (`23.27×`) وتصطدم بنقطة الانكسار (`Ridge Point`) في نموذج `Roofline`.
2. **معضلة الأهداف الدقيقة في الصور عالية الدقة وحل `SAHI` (`Slicing Aided Hyper Inference`):** عند تقليص صورة مراقبة جوية أو صناعية بدقة `256×256` تحتوي عيوباً صغيرة (`10×10` بكسل) مباشرة إلى مدخل كاشف `64×64`، يتلاشى الهدف إلى `2.5×2.5` بكسل فينهار الاستدعاء (`Recall = 0%`)! وبالمقابل، تقسيم الإطار عبر **`SAHI`** إلى شرائح متداخلة `64×64` بنسبة تداخل `25%` مع إسقاط الصناديق إلى الإحداثيات العالمية ودمجها عبر **`torchvision.ops.batched_nms`** يستعيد الاستدعاء والدقة إلى **`100%`** مع قياس منحنى باريتو الدقيق بين **نسبة التداخل (`0%` و`25%` و`40%`) وعدد الشرائح والكمون**.

### مصفوفة القرار الهندسي (أواخر 2026): التنميط وتوسيع الدقة المكانية

| عنق الزجاجة أو تحدي الدقة | الأسلوب الهندسي الموصى به (2026) | المقياس الكمي الحاكم | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **معرفة سبب بطء خط الرؤية** | **`torch.profiler` + `record_function` لكل مرحلة** | توزيع `self_cpu_time` و`CUDA kernel time` بين التجهيز والنموذج و`NMS` | تحسين أوزان الشبكة بينما التجهيز أو `NMS` يستهلك معظم الزمن |
| **تقييم جدوى تسريع الذاكرة مقابل الحساب** | **نموذج `Roofline` ($I = \text{FLOPs}/\text{Bytes}$)** | موقع الطبقة يمين أو يسار نقطة الانكسار $I^* = \Pi_{\text{peak}}/\beta_{\text{mem}}$ | افتراض أن تقليص `FLOPs` وحده يسرّع العمليات المقيّدة بالذاكرة |
| **كشف الأهداف الدقيقة في صور `4K` والدرون** | **`SAHI` بتداخل `20%–25%` + دمج `batched_nms` / `NMM`** | منحنى باريتو (`Recall` و`Precision` مقابل عدد الشرائح والكمون) | تقليص كامل الإطار `4K` إلى `640×640` وطمس العيوب الصغيرة |
| **اختيار الدقة عند التوسّع بين `CNN` و`ViT`** | **قياس التكلفة عبر `{64, 128, 192, 256}` قبل الاعتماد** | نسبة نمو `FLOPs` الخطية مقابل التربيعية في الانتباه | رفع الدقة المكانية لشبكات `ViT` دون الانتباه لانفجار عدد الرموز $N^2$ |

> **لماذا يتفوّق تداخل `SAHI 25%` على `0%` وعلى `40%` في منحنى باريتو؟**
> عند تداخل `0%` (`16` شريحة)، تنقسم الأهداف الواقعة على حدود الشرائح فتنخفض الدقة إلى `90.9%` بسبب الصناديق الجزئية؛ وعند تداخل `25%` (`25` شريحة)، يظهر كل هدف سليم بالكامل داخل شريحة واحدة على الأقل فنبلغ `100% Recall` و`100% Precision`؛ أما رفع التداخل إلى `40%` (`49` شريحة) فيضاعف الكمون مرتين تقريباً دون أي مكسب إضافي في الاستدعاء!

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["إطار عالي الدقة 256x256"] --> PROF["تنميط torch.profiler عبر 64 إلى 256"]
    PROF --> ROOF["نموذج Roofline ومقارنة CNN وViT"]
    IMG --> SLICE["تقسيم SAHI إلى شرائح 64x64 بتداخل 25%"]
    SLICE --> DET["كاشف GroupNorm FCN على كل شريحة"]
    DET --> NMS["إسقاط عالمي + دمج torchvision batched_nms"]
```

### 1. نموذج السقف العتادي (`Roofline Model`) والكثافة الحسابية

يحدّد نموذج `Roofline` الأداء الأقصى القابل للتحقيق (بوحدة `TFLOP/s`) بدلالة ذروة الحساب $\Pi_{\text{peak}}$ وعرض نطاق الذاكرة $\beta_{\text{mem}}$ والكثافة الحسابية $I$:

$$I = \frac{\text{FLOPs}}{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{activations}}}, \qquad \text{Perf}(I) = \min\!\left(\Pi_{\text{peak}},\; \beta_{\text{mem}} \cdot I\right), \qquad I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{mem}}}$$

إذا كان $I < I^*$ فالعملية **مقيّدة بعرض نطاق الذاكرة (`Memory-Bound`)**، وإذا كان $I \ge I^*$ فهي **مقيّدة بالقدرة الحسابية (`Compute-Bound`)**.

### 2. خطوة التقسيم وعدد الشرائح في `SAHI`

لصورة بأبعاد $H \times W$ وحجم شريحة $T$ ونسبة تداخل $r \in [0, 1)$، تُحسب خطوة التحريك $S$ والإحداثيات العالمية لكل صندوق محلي $(x_1, y_1, x_2, y_2)$ داخل الشريحة $(o_x, o_y)$ كالآتي:

$$S = \max\!\left(1,\; \operatorname{round}\!\left(T \cdot (1 - r)\right)\right), \qquad B_{\text{global}} = \left(x_1 + o_x,\; y_1 + o_y,\; x_2 + o_x,\; y_2 + o_y\right)$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختفاء العيوب والأهداف الدقيقة في الميدان** | `Recall` شبه صفري للأجسام أصغر من `16×16` بكسل | ضغط الإطار عالي الدقة مباشرة إلى مدخل صغير قبل الكشف | اعتماد تقسيم `SAHI` بتداخل `20%–25%` ودمج الصناديق عبر `batched_nms` |
| **2. تكرار الصناديق عند حدود شرائح `SAHI`** | هبوط `Precision` وظهور صندوقين متجاورين لنفس الهدف | غياب استبعاد الاكتشافات المقصوصة على الحواف أو ارتفاع عتبة `NMS IoU` | تصفية الحواف الداخلية مع تداخل `25%` وتطبيق `batched_nms` عالمياً |
| **3. انفجار زمن `ViT` عند مضاعفة الدقة** | تضاعف الكمون بأكثر من `4×` عند الانتقال من `128` إلى `256` | نمو مصفوفة الانتباه الذاتي تربيعياً مع عدد الرموز $N = (H/P)(W/P)$ | استخدام `FlashAttention` أو تقسيم `SAHI` على شرائح ثابتة الحجم |
| **4. قياسات كمون مضللة بسبب الإطلاق البارد** | تفاوت كبير في `p95` وتضخم أرقام التنميط الأولى | قياس أول استدعاء دون إطارات تسخين (`Warmup`) أو تحت تعدد خيوط عشوائي | تنفيذ تسخين قبل `torch.profiler` وتثبيت خيوط `CPU` وقياس `p50/p95` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مخطط **`Roofline`** اللوغاريتمي وتوسّع `CNN` مقابل `ViT`، ولوحة إطار `256×256` توضح فشل الكشف الكامل مقابل استعادة `SAHI 25%` لجميع الأهداف الدقيقة `10×10`، ومخطط باريتو لتداخل `SAHI` مع تفصيل أزمنة **`torch.profiler`** بالميكروثانية، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_latency_profiler.py --out /tmp/sdc_t06_s17.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_realtime_profiler_sahi_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [PyTorch Profiler Recipe — Official Performance Profiling Guide](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — الدليل الرسمي لاستخدام `torch.profiler.profile` ووسوم `record_function` وتحليل العمليات المكلفة.
- [Akyon et al. — Slicing Aided Hyper Inference (`SAHI`) for Small Object Detection](https://arxiv.org/abs/2202.06934) — الورقة المرجعية لخوارزمية التقسيم المتداخل `SAHI` لكشف الأجسام الصغيرة في الصور عالية الدقة.
- [TorchVision Docs — `torchvision.ops.batched_nms`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.batched_nms.html) — التوثيق الرسمي لدمج وتنقية الصناديق عبر الفئات والشرائح.
- [NVIDIA TensorRT Developer Guide — Latency & Throughput Optimization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html) — ممارسات قياس الأداء وضبط الكمون والحدود العتادية في الزمن الحقيقي.

### شروحات فيديو مختارة (YouTube)
- [PyTorch Foundation — Profiling and Optimizing PyTorch Applications with the PyTorch Profiler (Sabrina Smai)](https://www.youtube.com/watch?v=8Rr_8jy1_GY) *(EN — شرح رسمي تطبيقي لتنميط نماذج `PyTorch` واكتشاف اختناقات الأداء)*.
- [Ultralytics — How to Use SAHI with Ultralytics YOLO11 for Object Detection in Drone Footage](https://www.youtube.com/watch?v=ILqMBah5ZvI) *(EN — تطبيق عملي لاستدلال `SAHI` على لقطات الدرون وموازنة الدقة مع الزمن الحقيقي)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — مقرر ستانفورد المتكامل في الرؤية الحاسوبية ومعماريات `CNN` و`ViT`)*.

---

[المحطة السابقة: الاستدلال على الأجهزة الطرفية والتحسين](../16-edge-inference-and-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md)
