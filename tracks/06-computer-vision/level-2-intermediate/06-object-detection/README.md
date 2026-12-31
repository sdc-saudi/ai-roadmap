[مشروع المستوى المبتدئ: مصنّف صور مع تقييم متكامل](../../level-1-beginner/project-image-classifier-and-evaluation/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md)

---

# المحطة 06 — `Object detection` | كشف الأجسام (Object Detection)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/06-object-detection/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` اشتقاق `IoU`/`GIoU`/`CIoU` ومطابقة `DETR` الثنائية + `75 د` مختبر `torchvision.ops` و`FPN` و`batched_nms` و`linear_sum_assignment` + `45 د` تحدي المتعلّم `# TODO` لبناء مطابقة `Soft-NMS` الغاوسية + `25 د` بوابة `pytest` و`--out`) |
| **المتطلب السابق** | [مشروع المستوى المبتدئ — مصنّف صور مع تقييم متكامل](../../level-1-beginner/project-image-classifier-and-evaluation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/detector_and_nms.py`](examples/detector_and_nms.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_object_detection_checkpoint.py`](tests/test_object_detection_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في كشف الأجسام الإنتاجي لا يكفي تصنيف المشهد؛ بل يجب تحديد موقع كل كائن بدقة تحت ظروف التداخل والاختلاف الكبير في الأحجام. الاعتماد على خسارة `1 - IoU` البسيطة أو تطبيق كبت القيم غير القصوى بصورة عمياء عن الفئات (`Class-Agnostic NMS`) يؤدي مباشرة إلى كوارث صامتة: فالصناديق غير المتداخلة تملك تدرجاً صفرياً تماماً تحت `IoU` فتتجمد أوزان الانحدار، بينما يحذف `NMS` غير المميّز للفئات الأجسام المتراكبة من فئات مختلفة (مثل شخص يركب دراجة أو عامل يحمل أداة)!

تبني هذه المحطة منظومة كشف متكاملة باستخدام **`torchvision.ops`** (`box_iou` و`generalized_box_iou_loss` و`complete_box_iou_loss` و`batched_nms` و`FeaturePyramidNetwork`) و**`torch`** و**`scipy.optimize.linear_sum_assignment`** و**`cv2`** و**`matplotlib`**:
- **إثبات تدرج الصناديق غير المتداخلة عبر `torch.autograd`:** برهان عملي ورياضي على أن خسارة `1 - IoU` تنتج تدرجاً مساوياً لصفر بالضبط (`grad = 0.0`) عند انعدام التداخل، بينما تُولّد **`GIoU`** و**`CIoU`** تدرجات غير صفرية تقود الصندوق للتقارب ومحاذاة نسبة الأبعاد (`Aspect Ratio`) بنجاح يتجاوز `IoU > 0.90`.
- **مقارنة `torchvision.ops.batched_nms` المميّز للفئات مقابل `NMS` الأعمى للفئات:** إثبات كمّي وبصري لفقدان الاستدعاء (`Recall`) عند حذف أجسام متداخلة من فئات متباينة في المشهد نفسه.
- **هرم الميزات متعدد المقاييس `FeaturePyramidNetwork` (`FPN`) وتعيين الأهداف بلا مراسٍ (`FCOS`) مقابل مطابقة `DETR` الثنائية (`Hungarian Matching`):** تشغيل شبكة `FPN` فعلية عبر المستويات `P3` (`/8`) و`P4` (`/16`) و`P5` (`/32`)، وتوزيع الأهداف الصغيرة والمتوسطة والكبيرة حسب المقياس، ثم مقارنتها بمطابقة `1 إلى 1` الثنائية عبر `scipy.optimize.linear_sum_assignment` (دون الحاجة إلى `NMS` إطلاقاً!) مع تقييم صارم بمقياس **`AP@50` و`COCO mAP@[0.50:0.95]`**.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| سيناريو الكشف | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **كشف فوري عالي الدقة على الخادم أو `GPU`** | **`RT-DETR` (`End-to-End` بمطابقة ثنائية وبلا `NMS`) مع خسارة `CIoU`/`GIoU` + `L1`** | اختر كاشفاً أحادي المرحلة بلا مراسٍ (**`YOLO11` / `YOLOv10` NMS-Free**) عند النشر على أجهزة طرفية محدودة الذاكرة (`Edge INT8`) | استخدام كواشف المراسي الثابتة القديمة أو الاكتفاء بخسارة `L2` وحدها للصناديق |
| **مشاهد متعددة الأحجام (أجسام دقيقة وكبيرة معاً)** | **هرم ميزات `FPN` / `BiFPN` مع تعيين أهداف واعٍ بالمقياس (`P3` للصغير و`P5` للكبير)** | أضف تقسيم الشرائح المتداخلة (`SAHI`) للصور الجوية أو عالية الدقة (`4K`) ذات الأجسام الدقيقة جداً | تمرير خريطة ميزات واحدة ذات خطوة `/32` لاكتشاف أجسام أصغر من `24×24` بكسل |
| **تصفية التنبؤات الكثيفة (`Dense Heads`)** | **`torchvision.ops.batched_nms` (مميّز للفئات) مع تصفية مسبقة `score_thresh` + `Top-K`** | استخدم **`Soft-NMS`** في المشاهد شديدة الازدحام حيث تتداخل أجسام من الفئة نفسها، أو انتقل إلى **`DETR` بلا `NMS`** | تمرير `torchvision.ops.nms` الأعمى للفئات على مشاهد تحتوي أجساماً متراكبة متعددة الفئات |

> **متى لا تستخدم `DETR` / `RT-DETR` الكامل؟**
> إذا كان لديك متحكّم طرفي محدود الذاكرة جداً (مثل معالج `MCU` أو `CPU` ضعيف بلا `NPU`) أو ميزانية زمنية أقل من `5` مللي ثانية مع فئة واحدة بسيطة غير متداخلة، فإن كاشفاً التفافياً خفيفاً بلا مراسٍ ومعبّأً بدقة `INT8` يتفوق في الكمون وتكلفة الذاكرة على محوّل متعدد طبقات الانتباه المتقاطع.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["صورة RGB متعددة المقاييس"] --> BB["عمود فقري التفافي C3 و C4 و C5"]
    BB --> FPN["شبكة FeaturePyramidNetwork<br/>مستويات P3 و P4 و P5"]
    FPN --> FCOS["تعيين بلا مراس FCOS<br/>ثم تصفية batched_nms"]
    FPN --> DETR["مصفوفة تكلفة DETR<br/>مطابقة Hungarian واحد إلى واحد"]
    FCOS --> EVAL["تقييم COCO mAP من 0.50 إلى 0.95"]
    DETR --> EVAL
```

### 1. خسائر الصناديق: لماذا تنهار `IoU` وتنجح `GIoU` و`CIoU`؟

لصندوق متنبأ به $B$ وصندوق حقيقة أرضية $B^{gt}$، إذا كان $B \cap B^{gt} = \varnothing$ فإن $\text{IoU}(B, B^{gt}) = 0$ على كامل الجوار المحلي، وبالتالي ينعدم التدرج $\nabla_B (1 - \text{IoU}) = \mathbf{0}$ تماماً!
تحلّ **خسارة `GIoU`** (Rezatofighi et al. 2019) المشكلة بإضافة أصغر صندوق محيط جامع $C$ يحتوي كلا الصندوقين، وتطوّرها **خسارة `CIoU`** (Zheng et al. 2020) بإضافة عقوبة المسافة بين المركزين $\rho^2(\mathbf{b}, \mathbf{b}^{gt}) / c^2$ وعقوبة اتساق نسبة الأبعاد $\alpha v$:

$$\mathcal{L}_{\text{GIoU}} = 1 - \text{IoU} + \frac{|C \setminus (B \cup B^{gt})|}{|C|}$$

$$\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(\mathbf{b}, \mathbf{b}^{gt})}{c^2} + \alpha v, \qquad v = \frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h}\right)^2, \qquad \alpha = \frac{v}{(1 - \text{IoU}) + v}$$

حيث $c$ طول قطر أصغر صندوق محيط جامع $C$. هكذا يحصل الصندوق المنفصل على تدرج مباشر يدفعه نحو مركز الهدف ويضبط عرضه وارتفاعه في آن واحد.

### 2. مطابقة `DETR` الثنائية عبر خوارزمية هنغاريا (`Hungarian Matching`)

بدلاً من توليد آلاف الصناديق المكررة وتصفيتها لاحقاً بعملية `NMS` غير القابلة للاشتقاق، يُصدر `DETR` مجموعة ثابتة من $N_q$ استعلاماً ويحسب التبديل الأمثل $\hat{\sigma}$ الذي يطابق كل كائن حقيقي مع استعلام واحد فريد عبر تقليل مصفوفة التكلفة المركبة:

$$\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_{N_q}} \sum_{j=1}^{M} \Big[ -\lambda_{\text{cls}}\,\hat{p}_{\sigma(j)}(c_j) + \lambda_{L1}\,\|\hat{b}_{\sigma(j)} - b_j\|_1 + \lambda_{\text{GIoU}}\,\big(1 - \text{GIoU}(\hat{b}_{\sigma(j)}, b_j)\big) \Big]$$

ولأن كل كائن يرتبط باستعلام واحد فقط أثناء التدريب، يتعلم النموذج تلقائياً كبت التكرارات داخلياً عبر الانتباه الذاتي، فيخرج تنبؤات نظيفة دون `NMS`!

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تجمّد انحدار الصناديق المنفصلة** | ثبات خسارة الموقع عند `1.0` وتدرج `0.0` للأهداف البعيدة | استخدام خسارة `1 - IoU` المباشرة دون حدّ هندسي للمسافة أو الإغلاق | التحول فوراً إلى `complete_box_iou_loss` (`CIoU`) أو `generalized_box_iou_loss` (`GIoU`) |
| **2. اختفاء الأجسام المتداخلة من فئات مختلفة** | هبوط حاد في استدعاء الفئة الأقل ثقة (`bicycle` أو `helmet`) في المشاهد المركبة | تمرير `torchvision.ops.nms` الأعمى للفئات بدلاً من التجميع حسب الفئة | استبداله بعملية `torchvision.ops.batched_nms(boxes, scores, labels, iou_thresh)` |
| **3. عمى الكاشف أمام الأجسام الصغيرة** | تدهور `AP_small` رغم ارتفاع `AP_large` فوق `0.85` | قراءة الخرائط العميقة منخفضة الدقة (`/32`) فقط دون دمج `FPN` | تفعيل `FeaturePyramidNetwork` وتوجيه الأهداف الصغيرة إلى مستوى `P3` (`/8`) |
| **4. انهيار الدقة بسبب التكرارات الكثيفة** | قفزة في الإيجابيات الكاذبة عالية الثقة وتدني `COCO mAP@[0.50:0.95]` | إهمال `NMS` على الرؤوس الكثيفة أو ضبط `iou_thresh` مرتفعاً جداً (`0.85`) | ضبط `batched_nms` عند `0.45–0.55` أو اعتماد معمارية `DETR`/`RT-DETR` بمطابقة `1 إلى 1` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لاستعراض **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مسارات تحسين `1 - IoU` مقابل `GIoU` و`CIoU` للصناديق المنفصلة، ومقارنة `batched_nms` المميّز للفئات مقابل `NMS` الأعمى للفئات على مشهد متداخل، ومنحنيات الدقة والاستدعاء لهرم `FPN` ومطابقة `DETR` الثنائية بمقياس `COCO mAP@[0.50:0.95]`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/detector_and_nms.py --out /tmp/sdc_t06_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_object_detection_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Torchvision Official Docs — Detection Ops (`batched_nms`, `GIoU/CIoU`, `FeaturePyramidNetwork`)](https://docs.pytorch.org/vision/stable/ops.html) — التوثيق الرسمي لعمليات كشف الأجسام القياسية في `PyTorch`.
- [Rezatofighi et al. — Generalized Intersection over Union (`GIoU`)](https://arxiv.org/abs/1902.09630) — الورقة المؤسسة لمعالجة التدرج الصفري في الصناديق غير المتداخلة.
- [Zheng et al. — Distance-IoU & Complete-IoU (`DIoU` / `CIoU`) Loss](https://arxiv.org/abs/1911.08287) — إدراج مسافة المراكز واتساق نسبة الأبعاد لتسريع تقارب انحدار الصناديق.
- [Tian et al. — FCOS: Fully Convolutional One-Stage Object Detection](https://arxiv.org/abs/1904.01355) — المرجع القياسي للكشف بلا مراسٍ والتعيين متعدد المقاييس على `FPN`.
- [Carion et al. — End-to-End Object Detection with Transformers (`DETR`)](https://arxiv.org/abs/2005.12872) — طرح كشف الأجسام بوصفه تنبؤاً بالمجموعات ومطابقة ثنائية بلا `NMS`.
- [Zhao et al. — DETRs Beat YOLOs on Real-time Object Detection (`RT-DETR`)](https://arxiv.org/abs/2304.08069) — كاشف المحولات الفوري الافتراضي في الإنتاج الحديث.
- [SciPy Official Docs — `scipy.optimize.linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) — الخوارزمية المرجعية لحل مسألة التعيين الثنائي الهنغاري.

### شروحات فيديو مختارة (YouTube)
- [Aladdin Persson — Non Max Suppression Explained and PyTorch Implementation](https://www.youtube.com/watch?v=YDkjWEN8jNA) *(EN — شرح تطبيقي مباشر لخوارزمية NMS وتنفيذها في PyTorch)*.
- [CodeEmporium — DETR Explained](https://www.youtube.com/watch?v=r3lDNWYDGF4) *(EN — تفكيك هندسي لمعمارية DETR ومطابقة المجموعات الثنائية بلا NMS)*.

---

[مشروع المستوى المبتدئ: مصنّف صور مع تقييم متكامل](../../level-1-beginner/project-image-classifier-and-evaluation/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md)
