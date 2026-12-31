[المحطة السابقة: أساسيات تصنيف الصور](../04-image-classification-basics/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المبتدئ](../project-image-classifier-and-evaluation/README.md)

---

# المحطة 05 — `Vision evaluation metrics` | مقاييس التقييم في الرؤية الحاسوبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/05-vision-evaluation-metrics/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` اشتقاق `COCO mAP@[0.50:0.95]` و`Boundary F1` ومعايرة `ECE` + `45 د` مختبر `torchvision.ops.box_iou` و`cv2` و`scikit-learn` + `30 د` تحدي المتعلّم `# TODO` لبناء مدقق `ECE` وعتبة الرفض الآمن + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 04 — أساسيات تصنيف الصور](../04-image-classification-basics/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_metrics_suite.py`](examples/vision_metrics_suite.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_vision_metrics_checkpoint.py`](tests/test_vision_metrics_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

اختيار مقياس تقييم خاطئ في الرؤية الحاسوبية يخلق وهماً قاتلاً في الإنتاج: فكاشف الأجسام الذي يحقق `AP@50 = 0.85` قد يرسم صناديق فضفاضة تنهار عند `AP@75` أو يعجز تماماً عن رصد الأجسام الصغيرة (`AP_small`)، ومجزّئ صور طبية قد يفسد متوسط `mIoU` بالكامل بقيمة `NaN` لمجرد غياب فئة نادرة في إحدى الشرائح، ومصنّف عميق بدقة `92%` قد يُصدر ثقة مفرطة `99%` على صور مشوّشة أو مظلمة فيُفشل قرارات الرفض التلقائي (`Human-in-the-Loop Routing`)!

تستبدل هذه المحطة الأمثلة المصغّرة بحزمة تقييم إنتاجية حقيقية عبر **`torchvision.ops.box_iou`** و**`torch`** و**`cv2`** و**`numpy`** و**`scikit-learn`** و**`matplotlib`**:
- **معيار كشف الأجسام القياسي `COCO mAP@[0.50:0.95]` عبر `torchvision.ops.box_iou`:** حساب `AP@50` و`AP@75` والمتوسط عبر جميع العتبات العشر (`0.50, 0.55, ..., 0.95`) باستيفاء غلاف الدقة من `101` نقطة، مع مطابقة صارمة `1-to-1` تُعاقب التنبؤات المكررة كإيجابيات كاذبة (`FP`) وإثبات كمّي لتضخّم `AP` عند إهمال هذه العقوبة، بالإضافة إلى تفصيل الأداء حسب الحجم (`AP_small` و`AP_medium` و`AP_large`).
- **مقاييس التجزئة متعددة الفئات (`mIoU` و`Dice` و`Boundary F1`) مع معالجة آمنة للفئات الغائبة:** بناء مصفوفة الالتباس البكسلية المتجهة، واستبعاد الفئات التي ينعدم فيها المقام (`TP + FP + FN == 0`) لمنع تلف المتوسط بقيمة `NaN`، وقياس دقة الحدود المكانية `Boundary F1` عبر التدرج المورفولوجي `cv2.morphologyEx` وتحويل المسافة `cv2.distanceTransform`.
- **معايرة الثقة (`ECE` ومخطط الموثوقية وتحجيم الحرارة `Temperature Scaling`) وتقطيع التشوهات البصرية (`cv2`):** تدريب مصنّف `PyTorch` فعلي، ومعايرة درجاته الخام بدرجة حرارة مثلى $T^*$ تخفض `NLL` و`ECE` مع الحفاظ التام على دقة `Top-1` دون تغيير، ثم اختبار صموده عبر `5` شرائح تشويه بصرية حقيقية (`clean` و`gaussian_blur` و`low_light_gamma` و`sensor_noise` و`occlusion`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة البصرية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **كشف الأجسام (`Object Detection`)** | **`COCO mAP@[0.50:0.95]` + تفصيل `AP_small`/`AP_medium`/`AP_large` عبر `torchmetrics` / `pycocotools`** | أضف **`F1@IoU`** عند عتبة تشغيل ثابتة لمشغّل الإنتاج الذي يتخذ قرار إنذار فوري | الاكتفاء بمقياس `AP@50` وحده أو السماح بتكرار مطابقة نفس الصندوق الأرضي |
| **التجزئة الدلالية (`Segmentation`)** | **مصفوفة التباس تراكمية لمقاييس `mIoU` و`Dice` (مع استبعاد الفئات الغائبة) + `Boundary F1`** | استخدم **`Hausdorff Distance (HD95)`** في التصوير الطبي حيث تُعدّ أسوأ إزاحة حدّية حرجة | حساب `mIoU` لكل صورة منفردة ثم متوسطها بوجود فئات نادرة أو الاعتماد على `Pixel Accuracy` |
| **التصنيف وموثوقية القرار في الإنتاج** | **`Macro-F1` + معايرة `Temperature Scaling` (`ECE`) + شرائح التشوهات (`Blur`/`Low-Light`/`Occlusion`)** | أضف **التنبؤ الامتثالي (`Conformal Prediction`)** عند الحاجة لضمان تغطية إحصائية صارمة | إرسال احتمالات `Softmax` الخام غير المعايرة إلى قواعد قبول/رفض تلقائية |

> **متى لا يكفي تحسين `mAP` أو `Macro-F1` وحده لإطلاق النموذج؟**
> قد يرتفع `mAP@[0.50:0.95]` العام على مجموعة الاختبار النظيفة بينما تنهار شريحة الإضاءة المنخفضة (`low_light_gamma`) أو تنعدم معايرة الثقة (`ECE > 0.15`). **لا تُصدر قرار الإطلاق الإنتاجي أبداً من رقم إجمالي وحيد دون فحص شرائح الفشل ومعايرة الثقة معاً.**

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DET["تنبؤات كشف متعددة الفئات"] --> IOU["مصفوفة box_iou<br/>مطابقة صارمة 1 إلى 1"]
    IOU --> COCO["استيفاء COCO ذو 101 نقطة<br/>mAP على 10 عتبات وتفصيل الأحجام"]
    SEG["أقنعة تجزئة متعددة الفئات"] --> CM["مصفوفة التباس آمنة من NaN<br/>mIoU و Dice و Boundary F1"]
    CLS["درجات Logits لمصنف PyTorch"] --> TEMP["معايرة حرارة NLL<br/>خفض ECE وثبات Top-1"]
    TEMP --> SLICE["شرائح تشوهات cv2 الخمس<br/>Blur و LowLight و Noise و Occlusion"]
```

### 1. استيفاء `COCO` ذو `101` نقطة ومتوسط العتبات العشر (`mAP@[0.50:0.95]`)

لكل فئة $c$ وعتبة تداخل $\tau \in \{0.50, 0.55, \dots, 0.95\}$، نرتّب التنبؤات تنازلياً حسب الثقة، ونبني غلاف الدقة المتناقص $p_{\text{interp}}(r) = \max_{\tilde{r} \ge r} p(\tilde{r})$، ثم نأخذ المتوسط على شبكة استدعاء منتظمة من `101` نقطة:

$$\text{AP}(c, \tau) = \frac{1}{101} \sum_{r \in \{0.00,\, 0.01,\, \dots,\, 1.00\}} p_{\text{interp}}(r), \qquad \text{mAP@[0.50:0.95]} = \frac{1}{10\,|\mathcal{C}|} \sum_{\tau} \sum_{c \in \mathcal{C}} \text{AP}(c, \tau)$$

### 2. مصفوفة التباس التجزئة الآمنة من `NaN` (`mIoU` و`Dice`)

من مصفوفة الالتباس البكسلية $C \in \mathbb{N}^{K \times K}$، نحسب مجموعة الفئات الحاضرة فعلياً $\mathcal{C}_{\text{present}} = \{c : \text{TP}_c + \text{FP}_c + \text{FN}_c > 0\}$:

$$\text{IoU}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c + \text{FN}_c}, \qquad \text{Dice}_c = \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}, \qquad \text{mIoU} = \frac{1}{|\mathcal{C}_{\text{present}}|} \sum_{c \in \mathcal{C}_{\text{present}}} \text{IoU}_c$$

### 3. خطأ المعايرة المتوقع (`ECE`) وتحجيم الحرارة (`Temperature Scaling`)

بتقسيم التنبؤات إلى $M$ خانة ثقة $B_m$، يُقاس الفارق المرجّح بين الدقة الفعلية والثقة المتنبأ بها كما يلي:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|, \qquad T^* = \arg\min_{T > 0}\; \mathcal{L}_{\text{NLL}}\!\left(\text{softmax}\!\left(\frac{\mathbf{z}}{T}\right),\, y\right)$$

ولأن القسمة على عدد موجب $T^* > 0$ دالة رتيبة متزايدة، يبقى ترتيب أكبر فئة $\arg\max_k (z_k / T^*) = \arg\max_k z_k$ **متطابقاً تماماً (`Accuracy-Preserving`)** بينما تُصحَّح المبالغة في الثقة!

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عدم معاقبة التكرارات في `AP`** | قفزة وهمية في `AP@50` بنحو `+0.08` إلى `+0.20` | السماح لأكثر من تنبؤ بمطابقة نفس الصندوق الأرضي بوصفه `TP` | تتبع مصفوفة `matched[gt_idx]` لكل صورة وتحويل أي تطابق ثانٍ إلى `FP` |
| **2. تلف `mIoU` بقيمة `NaN`** | ظهور `mIoU = nan` في تقارير التحقق الدورية | قسمة `0 / 0` عند غياب فئة نادرة من شريحة التحقق وتنبؤات النموذج | تجميع مصفوفة الالتباس على كامل الشريحة واستبعاد الفئات ذات المقام الصفري |
| **3. ثقة مفرطة رغم دقة جيدة** | إرسال صور تالفة بثقة `98%` إلى قرار تلقائي خاطئ | غياب معايرة الاحتمالات (`ECE > 0.12`) بعد التدريب | ضبط حرارة مفردة $T^*$ على شريحة معايرة منفصلة ومراقبة `ECE` لكل شريحة تشويه |
| **4. عمى التقييم أمام الأجسام الصغيرة والتشوهات** | نجاح الاختبار النظيف وفشل الكاميرات الميدانية ليلاً أو عن بُعد | تجاهل تفصيل `AP_small` وشرائح الضبابية والإضاءة المنخفضة والحجب | اعتماد تفصيل الأحجام `small/medium/large` ومصفوفة شرائح تشوهات `cv2` إلزامياً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: منحنيات الدقة والاستدعاء عند `IoU=0.50` و`0.75` و`0.90`، ومخطط الموثوقية قبل وبعد تحجيم الحرارة $T^*$، وانهيار الدقة و`ECE` عبر شرائح التشوهات البصرية الخمس، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/vision_metrics_suite.py --out /tmp/sdc_t06_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_vision_metrics_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [COCO Official — Detection Evaluation Metrics (`mAP@[.50:.95]` & Scale Ranges)](https://cocodataset.org/#detection-eval) — المرجع القياسي المعتمد لحساب `AP` باستيفاء `101` نقطة وتفصيل `small`/`medium`/`large`.
- [Torchvision Official Docs — `torchvision.ops.box_iou`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html) — الدالة المعيارية المتجهة لحساب مصفوفة التداخل بين الصناديق المحيطة.
- [TorchMetrics Official Docs — `MeanAveragePrecision`](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html) — التوثيق الإنتاجي لمقاييس الكشف المتوافقة مع `pycocotools` في `PyTorch`.
- [Guo et al. — On Calibration of Modern Neural Networks (`ECE` & Temperature Scaling)](https://arxiv.org/abs/1706.04599) — الورقة المرجعية لخطأ المعايرة المتوقع `ECE` ومعايرة تحجيم الحرارة.
- [Hendrycks & Dietterich — Benchmarking Neural Network Robustness to Common Corruptions (`ImageNet-C`)](https://arxiv.org/abs/1903.12261) — المنهج القياسي لاختبار صمود النماذج البصرية تحت الضبابية والضوضاء وتغيّر الإضاءة.

### شروحات فيديو مختارة (YouTube)
- [Aladdin Persson — Mean Average Precision (mAP) Explained and PyTorch Implementation](https://www.youtube.com/watch?v=FppOzcDvaDI) *(EN — شرح عملي دقيق لخوارزمية mAP والمطابقة الصارمة 1 إلى 1 وتنفيذها في PyTorch)*.
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN — تفسير مصفوفة الالتباس ومقاييس الدقة والاستدعاء وF1 بوضوح بصري)*.

---

[المحطة السابقة: أساسيات تصنيف الصور](../04-image-classification-basics/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المبتدئ](../project-image-classifier-and-evaluation/README.md)
