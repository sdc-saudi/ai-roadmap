[المحطة السابقة: مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات تصنيف الصور](../04-image-classification-basics/README.md)

---

# المحطة 03 — `Feature extraction and augmentation` | استخراج الميزات وتكثير البيانات (Augmentation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/03-feature-extraction-and-augmentation/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` مزامنة الأهداف في `transforms.v2` وتطبيع كتل `HOG` وبصمة `pHash` + `45 د` مختبر `torchvision`/`cv2`/`Pillow` + `30 د` تحدي المتعلّم `# TODO` لكشف التسرب البصري بين المجموعات + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 02 — مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hog_and_augmentation.py`](examples/hog_and_augmentation.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_features_augmentation_checkpoint.py`](tests/test_features_augmentation_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل الكثير من مشاريع كشف الأجسام والتجزئة في الإنتاج بسبب خطأين صامتين في خط البيانات لا يرفعان أي استثناء برمجي: الأول هو تطبيق تكثير هندسي (`HorizontalFlip` أو `Affine` أو `RandomResizedCrop`) على الصورة وحدها بواجهة قديمة مع نسيان تحويل الصناديق المحيطة (`BoundingBoxes`) وأقنعة التجزئة (`Masks`) معها بالتزامن، فينهار التطابق (`IoU < 0.15`) ويتدرّب النموذج على تسميات مدمّرة! والخطأ الثاني هو **التسرب البصري الصامت (`Visual Data Leakage`)** حين تُقسَّم لقطات متتالية من نفس الكاميرا أو نفس المريض عشوائياً بين التدريب والتحقق، فتظهر نتائج تحقق خادعة (`98%`) ثم ينهار النموذج فور تشغيله على مشاهد جديدة.

تُصلح هذه المحطة عيب التطبيع الكاذب للخلية المفردة (`1x1`) وتقدّم هندسة تطبيقية متكاملة عبر **`torchvision.transforms.v2`** و**`cv2`** و**`Pillow`** و**`torch`** و**`numpy`**:
- **تكثير البيانات المتزامن مع الأهداف (`torchvision.transforms.v2`):** تغليف الصورة والصناديق والأقنعة داخل **`tv_tensors.Image`** و**`tv_tensors.BoundingBoxes`** و**`tv_tensors.Mask`**، وإثبات كمّي أن التكثير على الصورة فقط يدمّر التداخل (`IoU < 0.15`) بينما يحافظ `transforms.v2` (مع تعبئة مخصصة لكل نوع `fill={tv_tensors.Image: 232, tv_tensors.Mask: 0}` و`SanitizeBoundingBoxes`) على تطابق يتجاوز `0.95`!
- **واصف `HOG` الحقيقي بتطبيع الكتل المتداخلة `2x2 L2-Hys` + واصف `ORB` الثنائي:** بناء تطبيع الكتل المتداخلة `2x2` (مع القص عند `0.2` وإعادة التطبيع -> `1764` بُعداً لصورة `64x64`) ومطابقته مع **`cv2.HOGDescriptor`** لإثبات الثبات أمام خفض الإضاءة (`cosine >= 0.98`) والتمييز الحاد بين الاتجاهات الهندسية، إلى جانب مطابقة **`cv2.ORB_create`** بمسافة هامينغ (`Hamming`) ومقارنتها بالتمثيلات العميقة المتعلّمة (`DINOv2` و`ConvNeXt`).
- **كاشف التسرب البصري (`dHash` وبصمة `pHash` عبر `cv2.dct` + تدقيق التقسيم المجموعي):** استخراج بصمات إدراكية من `64` بتاً تفصل النسخ شبه المكررة (بعد إعادة ضغط `JPEG q=65` أو قص `4%` أو تغيير سطوع `15%`) عن المشاهد المستقلة بدقة واستدعاء `100%`، وتجميعها في عناقيد لمنع تسرب لقطات الكاميرا بين `Train` و`Val` (`leak_pairs: >0 -> 0`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **خط تكثير بيانات مع صناديق وأقنعة** | **`torchvision.transforms.v2` مع `tv_tensors` و`SanitizeBoundingBoxes`** | استخدم **`Albumentations`** عند الحاجة لتحويلات مجالية متخصصة (ضباب مطري، تشويه عدسات، أو صور طبية ثلاثية الأبعاد) | استخدام `torchvision.transforms` (الإصدار `v1` القديم) في مهام الكشف والتجزئة أو تمرير `fill` رقمي واحد يلوّث الأقنعة الثنائية |
| **استخراج ميزات بصرية للتصنيف والبحث الدلالي** | **تمثيلات مدرّبة مسبقاً (`DINOv2` / `SigLIP` / `ConvNeXt`)** | استخدم `HOG` أو `ORB` في الأنظمة الطرفية شديدة التقييد، أو محاذاة الهندسة (`Homography` / `SLAM`) حيث تتفوّق النقاط المحلية الصريحة | بناء مصنّف صور حديث يعتمد حصراً على `HOG` اليدوي عند توفر `PyTorch` |
| **منع التسرب البصري قبل تقسيم البيانات** | **تقسيم مجموعي حسب معرف الكاميرا/المريض/الفيديو + تدقيق بصمة `pHash` (`d_H <= 10`)** | أضف بحث أقرب الجيران على متجهات `DINOv2` عند احتمال وجود لقطات من زوايا مختلفة تماماً للمشهد نفسه | استخدام `train_test_split` العشوائي مباشرة على إطارات فيديو أو لقطات متتالية (`Burst Shots`) |

> **متى لا تستخدم القلب الأفقي (`RandomHorizontalFlip`) أو الدوران الكبير؟**
> **لا تُفعّل `RandomHorizontalFlip` أبداً في مهام قراءة النصوص العربية أو الإنجليزية (`OCR`)، أو إشارات المرور الاتجاهية (`يمين`/`يسار`)، أو الصور الطبية التي يحمل فيها التوضع التشريحي (`يسار`/`يمين`) دلالة تشخيصية!** لأن القلب الأفقي يغيّر الحقيقة الأرضية للفئة نفسها وليس مظهرها فحسب، فيضخّ تسميات خاطئة مباشرة في دالة الخسارة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DATA["مجموعة صور خام ولقطات متتالية"] --> PHASH["بصمة pHash عبر cv2.dct<br/>مسافة هامينغ وعزل العناقيد"]
    PHASH --> SPLIT["تقسيم مجموعي خالٍ من التسرب<br/>Train و Val منفصلان تماماً"]
    SPLIT --> AUG["تكثير متزامن transforms.v2<br/>Image و BoundingBoxes و Mask"]
    AUG --> FEAT["ميزات HOG بتطبيع كتل 2x2<br/>ونقاط ORB الثنائية أو شبكات عميقة"]
```

### 1. تطبيع كتل `HOG` المتداخلة (`2x2 L2-Hys Block Normalization`)

بعد تجميع مقادير التدرج الموزونة بالزاوية داخل خلايا `8×8` في `9` خانات اتجاهية ضمن $[0^\circ, 180^\circ)$، يُجمَّع كل `2×2` خلايا متجاورة في متجه كتلة $\mathbf{v} \in \mathbb{R}^{36}$ ويُطبَّع وفق معيار `L2-Hys` (تطبيع `L2` ثم قصّ القيم عند `0.2` ثم إعادة التطبيع):

$$\mathbf{v} \leftarrow \frac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}, \qquad \mathbf{v} \leftarrow \min(\mathbf{v},\; 0.2), \qquad \mathbf{v} \leftarrow \frac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}$$

لصورة `64×64` توجد `8×8` خلايا، ما ينتج `7×7 = 49` كتلة متداخلة، أي متجه سمات بُعده $49 \times 4 \times 9 = 1{,}764$. ولأن ضرب الإضاءة بثابت موجب $c > 0$ يضرب كل تدرج في $c$، يختصر $c$ في البسط والمقام فتتحقق **مناعة ضوئية شبه تامة** دون فقدان التمييز الاتجاهي.

### 2. البصمة الإدراكية الترددية (`DCT pHash`) ومسافة هامينغ (`Hamming Distance`)

تُحوَّل الصورة إلى رمادي `32×32` ثم يُطبَّق عليها **تحويل جيب التمام المتقطع الثنائي (`2D DCT`)** عبر `cv2.dct`:

$$F(u, v) = \alpha(u)\alpha(v)\sum_{y=0}^{N-1}\sum_{x=0}^{N-1} I(y, x)\cos\!\left[\frac{\pi(2y+1)u}{2N}\right]\cos\!\left[\frac{\pi(2x+1)v}{2N}\right]$$

نحتفظ بالمعاملات منخفضة التردد في الزاوية العليا اليسرى `8×8` (مع استبعاد مركّبة السطوع الثابت `DC` عند $F(0,0)$ من حساب الوسيط $m$)، ونبني بصمة ثنائية من `64` بتاً $b_k = \mathbb{1}[F_k > m]$. وتُقاس القرابة البصرية بين صورتين بمسافة هامينغ:

$$d_H(\mathbf{b}^{(1)}, \mathbf{b}^{(2)}) = \sum_{k=1}^{64} \left(b_k^{(1)} \oplus b_k^{(2)}\right)$$

تبقى النسخ شبه المكررة (بعد ضغط `JPEG` أو قص طفيف أو تعديل سطوع) عند $d_H \le 10$ بينما تبتعد المشاهد المستقلة إلى $d_H \ge 16$.

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عدم مزامنة الصناديق والأقنعة** | هبوط `mAP` و`IoU` التدريب رغم تحسن الخسارة الشكلية | تطبيق `Flip`/`Affine`/`Crop` على الصورة وحدها بواجهة قديمة | تمرير `(tv_img, {"boxes": tv_boxes, "masks": tv_mask, "labels": ...})` إلى `transforms.v2` |
| **2. تلوّث حدود القناع في `RandomAffine`** | تحوّل حواف التدوير الفارغة إلى فئة كائن أمامي (`IoU ~ 0.45`) | تمرير قيمة `fill=232` موحّدة تُعبّئ الصورة والقناع معاً بالرقم `232` | استخدام قاموس تعبئة حسب النوع: `fill={tv_tensors.Image: 232, tv_tensors.Mask: 0}` |
| **3. تطبيع خلية `1×1` مفردة في `HOG`** | تضخيم ضوضاء الخلايا المسطحة وانهيار التباين المحلي بين الخلايا | تطبيع كل خلية على حدة بدلاً من تطبيع كتل متداخلة `2×2` | تطبيق تطبيع `L2-Hys` على كتل `2×2` متداخلة أو استخدام `cv2.HOGDescriptor` مباشرة |
| **4. تسرب لقطات الكاميرا بين `Train`/`Val`** | دقة تحقق `98%` تنهار إلى `70%` فور النشر على عملاء جدد | تقسيم عشوائي على مستوى الصورة بدل مستوى المجموعة أو الجلسة | تجميع النسخ المتقاربة عبر `pHash` (`d_H <= 10`) وإلزام التقسيم المجموعي (`GroupSplit`) |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية المدمجة (`image/png`)** التي تقارن التزامن في `transforms.v2` مقابل الصناديق الفاسدة، وخريطة تدرجات `HOG`، ومصفوفة مسافات `pHash` (`16×16`) التي تكشف عناقيد التسرب، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/hog_and_augmentation.py --out /tmp/sdc_t06_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_features_augmentation_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيقات رسمية
- [Torchvision Official Docs — `transforms.v2` (`Image` / `BoundingBoxes` / `Mask`)](https://docs.pytorch.org/vision/stable/transforms.html) — المرجع الرسمي الأحدث لتكثير البيانات المتزامن للأهداف في `PyTorch`.
- [scikit-image — Histogram of Oriented Gradients (`HOG`) Block Normalization](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html) — الشرح التطبيقي لخوارزمية `HOG` وتطبيع الكتل المتداخلة `L2-Hys`.
- [Torchvision Official Guide — Getting Started with `transforms.v2`](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html) — أمثلة تطبيقية لبناء خطوط `RandomResizedCrop` و`SanitizeBoundingBoxes` المتزامنة.
- [OpenCV Official Tutorial — `ORB` (Oriented FAST and Rotated BRIEF)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_feature2d/py_orb/py_orb.markdown) — شرح الواصف الثنائي السريع المجاني من براءات الاختراع للمطابقة والمحاذاة.
- [Dr. Neal Krawetz — Looks Like It (Perceptual Hashing `dHash` & `pHash`)](https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html) — المقال الهندسي المرجعي لخوارزميات البصمات الإدراكية المعتمدة على `DCT` لكشف التكرار البصري.

### شروحات فيديو مختارة (YouTube)
- [Aladdin Persson — Pytorch Data Augmentation using Torchvision](https://www.youtube.com/watch?v=Zvd276j9sZ8) *(EN — تطبيق عملي منظم لبناء خطوط تكثير البيانات في PyTorch وTorchvision)*.
- [Computerphile — JPEG DCT, Discrete Cosine Transform (JPEG Pt2)](https://www.youtube.com/watch?v=Q2aEzeMDHMA) *(EN — شرح بصري ممتاز لتحويل DCT الثنائي الذي يقوم عليه ضغط الصور وبصمة pHash)*.

---

[المحطة السابقة: مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات تصنيف الصور](../04-image-classification-basics/README.md)
