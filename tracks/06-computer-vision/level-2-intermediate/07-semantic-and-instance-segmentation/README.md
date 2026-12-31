[المحطة السابقة: كشف الأجسام](../06-object-detection/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الكشف مفتوح المفردات وSAM 2](../07b-open-vocabulary-detection-and-sam2/README.md)

---

# المحطة 07 — `Semantic and instance segmentation` | التجزئة الدلالية وتجزئة الكائنات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/07-semantic-and-instance-segmentation/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` معمارية `U-Net` واشتقاق خسائر `Focal` و`Soft Dice`/`Tversky` وفصل `Watershed` + `75 د` مختبر تدريب `U-Net` ومقارنة `CE` مقابل `Dice+Focal` و`cv2.watershed` + `45 د` تحدي المتعلّم `# TODO` لبناء دالة خسارة `Tversky` القابلة للضبط + `25 د` بوابة `pytest` و`--out`) |
| **المتطلب السابق** | [المحطة 06 — كشف الأجسام](../06-object-detection/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/segmentation_and_instances.py`](examples/segmentation_and_instances.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_segmentation_checkpoint.py`](tests/test_segmentation_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في التجزئة الطبية والصناعية الحقيقية، قد تشغل الفئة الحرجة (مثل آفة دقيقة أو عيب مجهري على رقاقة) أقل من `4%` من بكسلات الصورة، بينما تحتكر الخلفية أكثر من `75%` منها. تدريب شبكة تجزئة بخسارة الإنتروبيا المتقاطعة غير الموزونة (`Unweighted Cross-Entropy`) تحت هذا التفاوت الحاد يدفع النموذج إلى تجاهل الفئة النادرة تماماً وتحقيق دقة بكسلية خادعة تفوق `96%` بينما يساوي `IoU` العيب صفراً! وعند الانتقال من التجزئة الدلالية إلى عدّ الكائنات المتلامسة، تفشل خوارزمية المكونات المتصلة الساذجة (`Connected Components / BFS`) وتدمج القطع المتلاصقة في كتلة واحدة ضخمة.

تبني هذه المحطة منظومة تجزئة حقيقية بالكامل باستخدام **`torch`** و**`torchvision.ops` (`masks_to_boxes`)** و**`cv2`** (`distanceTransform` و`morphologyEx` و`watershed`) و**`numpy`** و**`matplotlib`**:
- **بناء وتدريب شبكة `U-Net` فعلية بوصلات تخطٍّ (`Encoder-Decoder + Skip Connections`):** شبكة ترميز وفك ترميز (`Conv2d` + `ConvTranspose2d` + دمج القنوات المتخطية) على مشاهد صناعية/طبية تركيبية `64×64` ذات تفاوت شديد في الفئات (فئة العيب النادر `~1.2% < 4%` مع تباين إضاءة ومشتتات لونية تُبطل القواعد الثابتة).
- **مقارنة خسارة `Cross-Entropy` غير الموزونة مقابل خسارة `Focal` و`Soft Dice / Tversky + Focal`:** برهان كمّي على انهيار `CE` العادية على العيب النادر (`rare_IoU = 0.00`) بينما ترفع الخسارة المركبة **`Dice + Focal`** مقياس `rare_IoU` فوق `0.74` و`Boundary F1` فوق `0.94` على الشبكة والبيانات نفسها!
- **تقييم `mIoU` و`Boundary F1` الآمن من `NaN` وفصل الكائنات المتلامسة عبر `Distance Transform + cv2.watershed`:** استبعاد الفئات الغائبة من المقام دون تلف عددي، ثم فصل `4` كائنات متلامسة بدقة `4/4` مع استخراج صناديقها المحيطة عبر `torchvision.ops.masks_to_boxes` (بينما تدمجها المكونات المتصلة الساذجة في جسم واحد `1/4`).

### التوصية الإنتاجية الافتراضية (2026) ومقارنة أنماط التجزئة

| نمط التجزئة | التوصية الافتراضية (2026) | متى تختار هذا النمط؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **التجزئة الدلالية (`Semantic`)** | **`SegFormer` / `Mask2Former` أو `U-Net` حديث بخسارة `Dice + Focal`** | لفصل المناطق المتصلة (`Stuff`: طرق وعيوب وأنسجة) حيث لا نحتاج لترقيم كل قطعة على حدة | التدريب بخسارة `Cross-Entropy` غير موزونة مع فئات نادرة دون `5%` من البكسلات |
| **تجزئة الكائنات (`Instance`)** | **`Mask2Former` / `Mask R-CNN` / `YOLO-Seg` (أو `Watershed` للأقنعة الثنائية المتجانسة)** | لعدّ الكائنات المتلامسة (`Things`: خلايا ومنتجات ومركبات) واستخراج قناع وصندوق لكل كائن | الاعتماد على `BFS` أو `cv2.connectedComponents` وحدهما عند تلامس الكائنات |
| **التجزئة الشاملة (`Panoptic`)** | **`Mask2Former` / `OneFormer` الموحد (`Stuff + Things`)** | في القيادة الذاتية والروبوتات عندما يلزم فهم الخلفية الدلالية وترقيم كل كائن معاً | تشغيل شبكتين منفصلتين للتجزئة الدلالية وتجزئة الكائنات دون توحيد حدود التداخل |

> **متى لا يكفي استخدام `cv2.watershed` لفصل الكائنات المتلامسة؟**
> ينجح تحويل المسافة مع `Watershed` بامتياز في الكائنات محدّبة الشكل والمتماثلة هندسياً (كالخلايا والحبوب والقطع الدائرية)؛ لكنه ينكسر في الأجسام المتداخلة بشدة (`Heavy Occlusion`) أو ذات الأشكال المقعّرة المعقدة (مثل مشاة متشابكين)، وهنا يجب الانتقال إلى نماذج `Instance Segmentation` متعلَّمة مثل `Mask R-CNN` أو `Mask2Former` أو النماذج الموجهة بالأوامر (`SAM 2` في المحطة التالية `07b`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["صورة RGB غير متوازنة 64x64"] --> ENC["مرمز U-Net<br/>استخراج سياق متعدد المقاييس"]
    ENC --> DEC["مفكك U-Net مع وصلات التخطي<br/>استعادة الحدود الدقيقة"]
    DEC --> LOSS["خسارة مركبة<br/>Soft Tversky مع Focal Loss"]
    LOSS --> EVAL["تقييم آمن من NaN<br/>mIoU و Boundary F1"]
    DEC --> WS["تحويل المسافة مع cv2.watershed<br/>ثم masks_to_boxes"]
```

### 1. خسارة الإنتروبيا المتقاطعة مقابل `Focal Loss`

تُعامل خسارة `Cross-Entropy` جميع البكسلات بالوزن نفسه؛ فتغرق تدرجات الفئة النادرة (`< 4%`) داخل طوفان البكسلات السهلة للخلفية. تضيف **خسارة `Focal`** (Lin et al. 2017) عامل تعديل $(1 - p_t)^\gamma$ يخفض وزن البكسلات السهلة المصنفة بثقة عالية ويركز التدريب على البكسلات الصعبة والنادرة:

$$\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t), \qquad \gamma \ge 0$$

### 2. خسارة `Soft Dice` و`Soft Tversky` لتحسين التداخل مباشرة

بينما تعمل `Focal` على مستوى كل بكسل منفرد، تُحسّن **خسارة `Tversky`** (Salehi et al. 2017) مقياس التداخل الكلي مباشرة لكل فئة بغض النظر عن مساحتها النسبية، وتختزل إلى `Soft Dice` عندما $\alpha = \beta = 0.5$، بينما يرفع اختيار $\beta > \alpha$ العقوبة على السلبيات الكاذبة (`FN`) لحماية الفئات الطبية والصناعية النادرة:

$$\mathcal{L}_{\text{Tversky}} = 1 - \frac{\sum_i p_i g_i + \epsilon}{\sum_i p_i g_i + \alpha \sum_i p_i (1 - g_i) + \beta \sum_i (1 - p_i) g_i + \epsilon}$$

ويجمع التدريب الإنتاجي المتوازن بين الدالتين: $\mathcal{L}_{\text{total}} = w_f \mathcal{L}_{\text{Focal}} + w_t \mathcal{L}_{\text{Tversky}}$ لتثبيت التدرجات عند البداية وتحقيق حواف دقيقة وتداخل مرتفع على الفئة النادرة.

### 3. تقييم `mIoU` الآمن من `NaN` و`Boundary F1`

من مصفوفة الالتباس التراكمية نستبعد الفئات الغائبة ($\text{TP}_c + \text{FP}_c + \text{FN}_c = 0$) قبل أخذ المتوسط، ونقيس دقة الحواف عبر مطابقة الحدود المورفولوجية ضمن سماحية مسافة $\delta$ بكسل:

$$\text{mIoU} = \frac{1}{|\mathcal{C}_{\text{present}}|} \sum_{c \in \mathcal{C}_{\text{present}}} \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c + \text{FN}_c}, \qquad \text{BF1}_c = \frac{2\,P_c^{\delta}\,R_c^{\delta}}{P_c^{\delta} + R_c^{\delta}}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار الفئة النادرة تحت `Cross-Entropy`** | `Pixel Accuracy > 96%` لكن `rare_IoU == 0.00` | هيمنة بكسلات الخلفية (`> 95%`) على تدرج الخسارة غير الموزونة | اعتماد خسارة مركبة `Soft Dice / Tversky + Focal` ومراقبة `IoU` الفئة النادرة منفردة |
| **2. تشوّش حدود الأقنعة عند فك الترميز** | ارتفاع `mIoU` التقريبي مع تدني `Boundary F1` وتلاشي التفاصيل الدقيقة | غياب وصلات التخطي (`Skip Connections`) التي تنقل الميزات عالية الدقة | تمرير خرائط المرمّز المبكرة عبر `torch.cat` إلى مراحل المفكك في `U-Net` |
| **3. اندماج الأجسام المتلامسة في العدّ** | تسجيل `1` كائن ضخم بدلاً من `4` كائنات متجاورة | استخدام `cv2.connectedComponents` أو `BFS` مباشرة على القناع الدلالي | تطبيق `cv2.distanceTransform` لاستخلاص بذور المركز ثم `cv2.watershed` أو `Mask R-CNN` |
| **4. تلف تقارير التحقق بقيمة `NaN`** | ظهور `mIoU = nan` في شرائح لا تحتوي عيوباً نادرة | قسمة `0 / 0` عند غياب فئة من الحقيقة الأرضية والتنبؤ معاً | تجميع مصفوفة الالتباس على الشريحة واستبعاد الفئات ذات المقام الصفري بوضوح |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مقارنة بصرية بين الصورة الأصلية والحقيقة الأرضية وتنبؤ `CE` العادية مقابل `Dice + Focal U-Net`، ومنحنيات صعود `rare_IoU` عبر دورات التدريب، وفصل الكائنات الأربعة المتلامسة عبر `cv2.watershed` و`masks_to_boxes`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/segmentation_and_instances.py --out /tmp/sdc_t06_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_segmentation_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Ronneberger et al. — U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) — المعمارية المرجعية للتجزئة الدقيقة عبر الوصلات التخطية.
- [Lin et al. — Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) — الورقة المؤسسة لمعالجة اختلال الفئات الحاد بخفض وزن الأمثلة السهلة.
- [Salehi et al. — Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks](https://arxiv.org/abs/1706.05721) — تعميم خسارة `Dice` للتحكم غير المتماثل بين `FP` و`FN` في التجزئة النادرة.
- [He et al. — Mask R-CNN](https://arxiv.org/abs/1703.06870) — المرجع الأساسي لتجزئة الكائنات (`Instance Segmentation`).
- [Cheng et al. — Masked-attention Mask Transformer for Universal Image Segmentation (`Mask2Former`)](https://arxiv.org/abs/2112.01527) — المعمارية الموحدة الحديثة للتجزئة الدلالية والكائنية والشاملة.
- [OpenCV Official Tutorial — Image Segmentation with Watershed Algorithm](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_watershed/py_watershed.markdown) — الدليل التطبيقي لفصل الأجسام المتلامسة عبر تحويل المسافة والبذور المتحكم بها.

### شروحات فيديو مختارة (YouTube)
- [Aladdin Persson — PyTorch Image Segmentation Tutorial with U-NET](https://www.youtube.com/watch?v=IHq1t7NxS8k) *(EN — بناء شبكة U-Net من الصفر وتدريبها عملياً في PyTorch)*.
- [DigitalSreeni — Understanding U-Net Architecture and Building It from Scratch](https://www.youtube.com/watch?v=GAYJ81M58y8) *(EN — شرح بصري تفصيلي لمراحل الترميز والوصلات التخطية في U-Net)*.

---

[المحطة السابقة: كشف الأجسام](../06-object-detection/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الكشف مفتوح المفردات وSAM 2](../07b-open-vocabulary-detection-and-sam2/README.md)
