[المحطة السابقة: تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نماذج الرؤية واللغة متعددة الوسائط (VLMs)](../14-multimodal-vision-language-models/README.md)

---

# المحطة 13 — `3D vision and depth overview` | الرؤية ثلاثية الأبعاد والتثليث وتقدير العمق (`StereoSGBM` و`SILog`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/13-3d-vision-and-depth-overview/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل `HF_HUB_OFFLINE=1`) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` اشتقاق الإسقاط المنظوري وتشوه العدسة والهندسة فوق القطبية وخسارة `SILog` ومقارنة `3DGS` و`NeRF` و`Depth Anything V2` + `75 د` مختبر التثليث باستخدام `RANSAC` وخريطة التفاوت الكثيفة `StereoSGBM` وشبكة العمق الأحادي عبر `SILogLoss` + `45 د` تحدي المتعلّم `# TODO` لبناء خسارة `SILog` ومواءمة المقياس المتوسطي + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 12 — تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pinhole_stereo_depth.py`](examples/pinhole_stereo_depth.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_3d_vision_depth_checkpoint.py`](tests/test_3d_vision_depth_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تحويل الصور ثنائية الأبعاد إلى فهم هندسي متري بالأمتار في الروبوتات والقيادة الذاتية والتوائم الرقمية يتطلب الربط المتكامل بين **الهندسة الإسقاطية متعددة المناظر** و**الشبكات العصبية لتقدير العمق الأحادي**:
1. **الإسقاط المنظوري وتشوه العدسة والتثليث عبر `RANSAC` (`OpenCV`):** إسقاط مشهد ثلاثي الأبعاد عبر كاميرتين معايَرتين بتشوه قطري ومماسي (`cv2.projectPoints`)، وإزالة التشوه (`cv2.undistortPoints`)، وتقدير المصفوفتين الأساسية والجوهرية (`cv2.findFundamentalMat` و`cv2.findEssentialMat` مع `RANSAC`) في وجود `15%` من التطابقات الشاذة، واستعادة الدوران والإزاحة (`cv2.recoverPose`)، ثم إعادة بناء الإحداثيات ثلاثية الأبعاد عبر **`cv2.triangulatePoints`** بدقة إعادة إسقاط تحت-بكسل (`< 0.5 px`).
2. **التفاوت المجسم الكثيف (`cv2.StereoSGBM_create`):** توليد زوج صور مجسّم مصحّح غني بالنسيج (`64×96`) بعمق مرجعي معلوم، وحساب خريطة التفاوت الكثيفة عبر `StereoSGBM` وتحويلها إلى عمق متري $Z = \frac{f \cdot B}{d}$ مع قياس `AbsRel` و$\delta_1$.
3. **العمق الأحادي وخسارة اللوغاريتم الثابتة للمقياس (`SILog` في `PyTorch`):** إثبات ثبات خسارة إيجن `SILog` أمام ضرب التوقعات بأي معامل مقياس موجب $c > 0$ (بينما تنفجر خسارة `L1` بأكثر من `20×`!)، وتدريب شبكة عمق أحادي مدمجة بطبقات `GroupNorm` دون اتصال.

### مصفوفة القرار الهندسي (أواخر 2026): تمثيلات الرؤية ثلاثية الأبعاد وتقدير العمق

| التمثيل أو النموذج (2026) | طبيعة الخرج وزمن التصيير | أبرز نقطة قوة | القيد الأساسي الواجب مراعاته |
| :--- | :--- | :--- | :--- |
| **السحب النقطية و`TSDF` (`Point Clouds / Voxels`)** | إحداثيات مترية صريحة أو شبكة حجمية موقّعة | هندسة مترية دقيقة جاهزة لتخطيط المسار وتجنب التصادم في الروبوتات | استهلاك ذاكرة مرتفع في `TSDF` للمشاهد الواسعة وفراغات سطحية في السحب النقطية |
| **العمق الأحادي التأسيسي (`Depth Anything V2`)** | خريطة عمق كثيفة من صورة واحدة (`< 30ms` على GPU) | عموم عالٍ جداً على المشاهد الداخلية والخارجية بدون كاميرا مجسمة | ينتج عمقاً نسبياً (ثابت المقياس أو الترتيب) يحتاج معايرة مترية إذا لزم القياس بالمتر |
| **حقول الإشعاع العصبية (`NeRF`)** | تمثيل ضمني عبر شبكة `MLP` وتكامل أشعة | دقة عالية في النمذجة الضوئية وضغط حجم النموذج على القرص | بطء التدريب والتصيير (غالباً بعيد عن الزمن الحقيقي دون تسريع هجين) |
| **البقع الغاوسية ثلاثية الأبعاد (`3D Gaussian Splatting — 3DGS`)** | ملايين الإهليلجات الغاوسية الصريحة بتصيير تنقيطي (`> 100 FPS`) | جودة بصرية فائقة مع تصيير فوري وقابلية تحرير مباشر للمشهد | حجم ذاكرة أكبر على القرص وحساسية لأخطاء معايرة الكاميرات (`COLMAP` / `Pose`) |

> **متى تفضّل الرؤية المجسّمة (`StereoSGBM` / `FoundationStereo`) على العمق الأحادي (`Depth Anything V2`)؟**
> في الملاحة الصناعية والقيادة الذاتية حيث يُشترط قياس المسافة المترية المطلقة بالمتر بدقة مضمونة فيزيائياً، توفّر الكاميرات المعايَرة ذات خط الأساس المعلوم $B$ عمقاً مترياً خالياً من غموض المقياس؛ بينما يتفوق العمق الأحادي في المناطق الملساء الخالية من النسيج وعند توفّر كاميرا واحدة فقط.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    P3D["نقاط ثلاثية الأبعاد ومشهد مجسم"] --> EPI["إسقاط بتشوه عدسة وإزالة تشوه ثم RANSAC F وE وتثليث 3D"]
    P3D --> SGBM["زوج مجسم مصحح 64x96 وحساب التفاوت الكثيف StereoSGBM"]
    SGBM --> DEPTH["استعادة العمق المتري Z = fB / d وقياس AbsRel وdelta1"]
    RGB["صور أحادية المنظور 48x64"] --> SILOG["شبكة عمق أحادي GroupNorm بخسارة SILog الثابتة للمقياس"]
```

### 1. نموذج الكاميرا ذات الثقب والقيد فوق القطبي وعمق التفاوت المجسم

ترتبط النقطة ثلاثية الأبعاد المتجانسة $\tilde{X}$ بإحداثيات البكسل المتجانسة $\tilde{u}$ عبر مصفوفة المعايرة الداخلية $K$ والوضعية $[R \mid t]$، ويحقق كل زوج مطابق غير مشوّه القيد فوق القطبي، بينما يرتبط العمق المتري $Z$ بالتفاوت الأفقي $d$ في الزوج المصحّح:

$$s\tilde{u} = K[R \mid t]\tilde{X}, \qquad x'^\top F x = 0, \qquad Z = \frac{f \cdot B}{d}$$

### 2. خسارة اللوغاريتم الثابتة للمقياس (`Eigen SILog Loss`)

بسبب غموض المقياس الكلي في الصور الأحادية، تعرّف خسارة `SILog` فرق اللوغاريتم $d_i = \log \hat{z}_i - \log z_i$ وتطرح مربع متوسطه الموزون بالمعامل $\lambda \in [0, 1]$؛ وعند $\lambda = 1$ تصبح الخسارة ثابتة رياضياً تماماً أمام أي ضرب بمقياس موجب $c > 0$:

$$\mathcal{L}_{\text{SILog}}(\hat{z}, z) = \frac{1}{n}\sum_{i=1}^{n} d_i^2 - \frac{\lambda}{n^2}\left(\sum_{i=1}^{n} d_i\right)^2, \qquad d_i = \log \hat{z}_i - \log z_i$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انحراف كبير في التثليث وإعادة الإسقاط (`> 5px`)** | تشوّه السحابة النقطية وتضاعف خطأ الدوران عند الحواف | تمرير نقاط مشوّهة بالعدسة مباشرة إلى `findEssentialMat` و`triangulatePoints` | تشغيل `cv2.undistortPoints(..., P=K)` دائماً قبل تقدير `F`/`E` والتثليث |
| **2. تدمير مصفوفة `F` بسبب تطابقين شاذين فقط** | خطأ دوران يتجاوز `30°` وفشل `recoverPose` | استخدام خوارزمية النقاط الثماني الخطية بدون عزل الشواذ | تفعيل `cv2.FM_RANSAC` و`cv2.RANSAC` بعتبة بكسل محكمة (`1.0–1.5px`) |
| **3. قيم عمق `16×` أصغر من الحقيقة في `StereoSGBM`** | ظهور مسافات مترية خاطئة تماماً رغم صحة شكل الخريطة | نسيان أن خرج `StereoSGBM.compute` مخزّن بصيغة `int16` مضروبة في `16` | القسمة الإلزامية `disp = disp_fixed.astype(np.float32) / 16.0` مع قناع `disp > 1.5` |
| **4. انفجار التدرجات أو تقييم ظالم للعمق الأحادي** | ارتفاع خطأ `L1` رغم دقة الترتيب النسبي للأجسام | مقارنة عمق نسبي مباشرة بالعمق المتري دون مواءمة مقياس أو استخدام `SILog` | التدريب عبر `ScaleInvariantLogLoss` والتقييم بعد المواءمة المتوسطية `median(z_gt) / median(z_pred)` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: خريطة العمق المتري من `StereoSGBM` مع `AbsRel` و$\delta_1$، ومقارنة السحابة النقطية المثلثة ثلاثية الأبعاد ضد المواقع الحقيقية ومواقع الكاميرتين، وخريطة العمق الأحادي من شبكة `GroupNorm` مع منحنى تقارب خسارة `SILog`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (بوضع غير متصل بالكامل):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/pinhole_stereo_depth.py --out /tmp/sdc_t06_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_3d_vision_depth_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Middlebury Stereo Vision Evaluation](https://vision.middlebury.edu/stereo/) — المعيار البحثي القياسي لتقييم خوارزميات التفاوت والعمق المجسّم.
- [Yang et al. — Depth Anything V2](https://arxiv.org/abs/2406.09414) — النموذج التأسيسي الحديث لتقدير العمق الأحادي عالي التفاصيل من صورة واحدة.
- [Kerbl et al. — 3D Gaussian Splatting for Real-Time Radiance Field Rendering (`3DGS`)](https://arxiv.org/abs/2308.04079) — الورقة المؤسسة لتمثيل المشاهد ثلاثية الأبعاد وتصييرها الفوري بالبقع الغاوسية.
- [Eigen et al. — Depth Map Prediction from a Single Image using a Multi-Scale Deep Network (`SILog`)](https://arxiv.org/abs/1406.2283) — الورقة الأصلية التي اشتقت خسارة اللوغاريتم الثابتة للمقياس (`SILog`) ومقاييس `AbsRel` و$\delta_1$.
- [Hugging Face Transformers — Depth Anything V2 Documentation](https://huggingface.co/docs/transformers/model_doc/depth_anything_v2) — التوثيق الرسمي لتشغيل استدلال العمق الأحادي في `transformers`.
- [OpenCV 4.x Official Tutorials (GitHub) — Depth Map from Stereo Images](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_calib3d/py_depthmap/py_depthmap.markdown) — الدليل التطبيقي الرسمي لحساب خرائط التفاوت المجسم عبر `OpenCV`.
- [OpenCV 4.x Official Tutorials (GitHub) — Epipolar Geometry](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_calib3d/py_epipolar_geometry/py_epipolar_geometry.markdown) — المرجع العملي لحساب المصفوفة الأساسية والخطوط فوق القطبية في `OpenCV`.

### شروحات فيديو مختارة (YouTube)
- [Y Me — Epipolar Geometry Explained Simply | Computer Vision & Stereo Vision](https://www.youtube.com/watch?v=6ESEkAXE1-Y) *(EN — شرح هندسي واضح للمصفوفتين الأساسية والجوهرية والخطوط فوق القطبية)*.
- [Bilawal Sidhu — 3D Gaussian Splatting Explained](https://www.youtube.com/watch?v=sQcrZHvrEnU) *(EN — مقارنة بصرية لآلية عمل 3DGS وتفوقها في سرعة التصيير على NeRF)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — سلسلة محاضرات ستانفورد التي تغطي الهندسة ثلاثية الأبعاد والتمثيلات العصبية للمشاهد)*.

---

[المحطة السابقة: تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نماذج الرؤية واللغة متعددة الوسائط (VLMs)](../14-multimodal-vision-language-models/README.md)
