[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المحطة السابقة: نقل التعلّم في الرؤية الحاسوبية](../10-transfer-learning-for-vision/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `Object detection and tracking prototype` | نموذج أولي لكشف الأجسام وتتبعها

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`06-computer-vision`) — مشروع المستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **750 دقيقة (`12.5 ساعة`)** (`120 د` تصميم مشاهد الفيديو متعددة المقاييس ومزامنة `transforms.v2` للصورة والصندوق والقناع + `210 د` بناء وتدريب كاشف `FPN` مع خسارة `GIoU` و`batched_nms` ومجزئ `U-Net` مع `Soft Dice` + `210 د` بناء متتبع `ByteTrack` بمرشح كالمان سباعي الأبعاد وخوارزمية هنغاريا وتصدير `SafeTensors` و`ONNX Runtime` + `210 د` مقيّم `COCO mAP` وشرائح التشوهات وبوابة `Pydantic v2 CLI` واختبارات `pytest`) |
| **بيئة التشغيل** | `T4 GPU` في `Colab` للتوسع على مقاطع فيديو عالية الدقة، مع تشغيل حتمي كامل بلا اتصال على `CPU` محلي (حزمة `starter/pyproject.toml` واختبارات `pytest`) |
| **المتطلبات السابقة** | إكمال محطات المستوى المتوسط (`06` و`07` و`07b` و`08` و`09` و`10`) |
| **الحزم الفعلية** | `torch>=2.5` و`torchvision>=0.20` و`scipy>=1.13` و`opencv-python-headless>=4.10` و`safetensors>=0.4` و`onnx>=1.16` و`onnxruntime>=1.19` و`pydantic>=2.9` و`numpy>=1.26` |
| **الشهادة المقترحة** | [NVIDIA DLI Computer Vision Certificate](https://www.nvidia.com/en-us/training/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/sdc_t06_p2_det_seg_track/__init__.py`](starter/sdc_t06_p2_det_seg_track/__init__.py) · [`starter/sdc_t06_p2_det_seg_track/cli.py`](starter/sdc_t06_p2_det_seg_track/cli.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

تعاني النماذج الأولية الساذجة في أنظمة مراقبة الفيديو الصناعية والمرورية من ثلاثة قصورات تمنع انتقالها إلى الإنتاج: الاعتماد على مقياس كشف واحد يعجز عن التقاط الأجسام الصغيرة والكبيرة معاً، وانفصال تكثير البيانات بين الصورة والصناديق والأقنعة مما يفسد إحداثيات التدريب، وانقطاع مسارات الأجسام وتبدل معرّفاتها (`ID Switches`) فور مرورها خلف عائق جزئي، فضلاً عن غياب فحص التطابق العددي عند تصدير النماذج إلى محركات الاستدلال مثل `ONNX Runtime`.

يبني هذا المشروع الختامي حزمة برمجية معيارية قابلة للتثبيت (**`sdc_t06_p2_det_seg_track`**) توحّد مهارات المستوى المتوسط كاملةً في خط إنتاجي متكامل:

1. **توليد الفيديو متعدد المقاييس ومزامنة `transforms.v2` (`dataset.py`):**
   - تركيب مقاطع فيديو `RGB` حتمية (`64×64` وقابلة للتوسعة إلى `96×96`) تحتوي أجساماً متحركة بثلاثة مقاييس فيزيائية متمايزة هندسياً دون اختصار لوني (`small_beacon` و`medium_rover` و`large_carrier`) تعبر خلف عمود احتجاب أمامي.
   - مزامنة التحويلات الهندسية للصورة والصناديق والأقنعة معاً عبر **`torchvision.transforms.v2`** (`tv_tensors.Image` و`tv_tensors.BoundingBoxes` و`tv_tensors.Mask`) مع تدقيق آلي يثبت تطابق الانعكاس الأفقي بصفر خطأ بكسلي.
   - توليد شرائح تشوهات الكاميرا عبر `cv2` (`clean` و`blur` و`low_light`).
2. **الكشف الهرمي `FPN` والتجزئة الكثيفة `U-Net` وبوابات `SafeTensors` و`ONNX` (`models.py`):**
   - بناء كاشف **`CompactFPNDetector`** فوق **`torchvision.ops.FeaturePyramidNetwork`** (`P2/P3/P4`) وتدريبه بخسارة **`generalized_box_iou` (`GIoU`)** وتصفيته عبر **`torchvision.ops.batched_nms`**.
   - بناء مجزئ **`CompactUNetSegmenter`** بوصلات التخطي وتدريبه بمزيج الإنتروبيا المتقاطعة الموزونة وخسارة **`Soft Dice`** متعددة الفئات.
   - حفظ الأوزان واستعادتها عبر **`safetensors.torch`** مع بصمة `SHA-256` وفحص تطابق `< 1e-6`، وتصدير كلا النموذجين إلى **`ONNX`** والتحقق من التطابق العددي عبر **`onnxruntime.InferenceSession`** بعتبة `< 1e-4`.
3. **تتبع الفيديو `ByteTrack` والتقييم الشامل وبوابة الإطلاق (`tracker.py` + `evaluator.py` + `cli.py`):**
   - تشغيل مرشح كالمان سباعي الأبعاد مع خوارزمية هنغاريا (`scipy.optimize.linear_sum_assignment`) في متتبع **`ByteTrack` ثنائي المرحلة** على مخرجات الكاشف الفعلية عبر الاحتجاب، ومقارنته كمياً بمتتبع `SORT` أحادي العتبة بمقاييس `MOTA` و`IDF1` وتبدلات الهوية الحقيقية.
   - حساب **`COCO mAP@[0.50:0.95]`** (باستيفاء `101` نقطة عبر `10` عتبات `IoU`) إجمالياً ولكل شريحة مقياس (`small` و`medium` و`large`)، وحساب **`mIoU`** الآمن من `NaN` ومقياس **`Boundary F1`** المورفولوجي، وإصدار قرار الإطلاق عبر `Pydantic v2` وواجهة `CLI` (`exit 0` للقبول و`1` للرفض).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **الكشف والتجزئة متعددة المقاييس** | **جذع هرمي `FPN` مع خسارة `GIoU`/`CIoU` و`batched_nms` (أو `RT-DETR` طرف-لطرف) + `U-Net`/`SegFormer` للأقنعة** | استخدم `Grounded-SAM2` للتوسيم الأولي خارج الخط الحرج قبل تقطيره إلى نموذج سريع | تشغيل كاشف أحادي المقياس يعجز عن رؤية الأجسام الصغيرة في المشهد نفسه |
| **تتبع الأجسام عبر الفيديو** | **`ByteTrack` (مرشح كالمان 7D + ربط هنغاري ثنائي المرحلة)** | أضف تعويض حركة الكاميرا وبصمة مظهر `Re-ID` (`BoT-SORT`) عند اهتزاز الكاميرا أو الاحتجاب الطويل | حذف الكشوفات متوسطة الثقة قبل التتبع أو حساب تبدلات الهوية بمعادلة شكلية ثابتة |
| **توثيق النماذج وتسليم الاستدلال** | **أرشيف `SafeTensors` ببصمة `SHA-256` + رسم `ONNX Runtime` مفحوص التطابق (`< 1e-4`)** | انتقل إلى تكميم `INT8` عبر `TensorRT`/`OpenVINO` في المستوى الرابع لضغط الكمون الطرفي | شحن رسم `ONNX` إلى الإنتاج دون اختبار تطابق عددي آلي أمام مخرجات `PyTorch` |

> **متى لا ندمج الكشف والتجزئة الكثيفة والتتبع معاً في خط واحد لكل إطار؟**
> إذا كان النظام يحتاج فقط إلى عدّ المركبات العابرة لخط افتراضي بسرعات عالية (`>= 60 FPS` على معالج طرفي محدود)، فإن تشغيل مجزئ كثيف على كامل الإطار يضاعف الكلفة الحسابية دون عائد؛ اكتفِ حينها بكاشف الصناديق السريع مع `ByteTrack`، وشغّل التجزئة الكثيفة فقط داخل مناطق الاهتمام المقصوصة (`ROI Cropping`) عند الحاجة لقياس المساحة الدقيقة.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DATA["1. dataset.py<br/>فيديو RGB متعدد المقاييس S وM وL<br/>مزامنة transforms.v2 وشرائح cv2"] --> FPN["2a. CompactFPNDetector<br/>هرم P2 وP3 وP4 وخسارة GIoU<br/>تصفية batched_nms"]
    DATA --> UNET["2b. CompactUNetSegmenter<br/>وصلات تخطي وخسارة CE + Soft Dice"]
    FPN --> TRK["3. tracker.py<br/>مرشح كالمان 7D وهنغاريا<br/>متتبع ByteTrack ثنائي المرحلة"]
    FPN --> PAR["4. بوابة التطابق العددي<br/>SafeTensors SHA-256 وONNX Runtime"]
    UNET --> PAR
    TRK --> GATE["5. evaluator.py وcli.py<br/>COCO mAP وmIoU وBoundary F1 وIDF1<br/>بوابة Pydantic JSON وخروج 0 أو 1"]
    PAR --> GATE
```

### المعادلات الحاكمة للكشف الهرمي والتجزئة والتطابق العددي

1. **خسارة صندوق الإحاطة المعممة (`GIoU Loss`) واستيفاء `COCO mAP@[0.50:0.95]`:**
   لكل صندوق متوقع $\hat{B}$ وصندوق مرجعي $B$ وأصغر صندوق مغلّف مشترك $C$:

$$\mathcal{L}_{\text{GIoU}}(\hat{B}, B) = 1 - \left(\frac{|\hat{B} \cap B|}{|\hat{B} \cup B|} - \frac{|C \setminus (\hat{B} \cup B)|}{|C|}\right), \qquad \text{mAP}_{[.50:.95]} = \frac{1}{10\,|\mathcal{C}|}\sum_{\tau \in \{0.50,\dots,0.95\}}\sum_{c \in \mathcal{C}}\frac{1}{101}\sum_{r \in \{0.00,\dots,1.00\}} \max_{\tilde{r} \ge r} P_{c,\tau}(\tilde{r})$$

2. **مقياس `mIoU` الآمن من الفئات الغائبة وبوابة تطابق `ONNX Runtime`:**

$$\text{mIoU} = \frac{1}{|\mathcal{C}_{\text{present}}|}\sum_{c:\,|P_c \cup G_c| > 0} \frac{|P_c \cap G_c|}{|P_c \cup G_c|}, \qquad \max_{x}\left\|\mathbf{f}_{\text{PyTorch}}(x) - \mathbf{f}_{\text{ONNXRuntime}}(x)\right\|_{\infty} < 10^{-4}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار `mAP_small` رغم ارتفاع `mAP_large`** | ضياع الأجسام الصغيرة (`10×10`) تماماً في المخرجات | التنبؤ من خريطة ميزات عميقة واحدة ذات خطوة خشنة (`stride 16`) | ربط مستويات `FeaturePyramidNetwork` بحيث تُسند الأجسام الصغيرة إلى المستوى عالي الدقة `P2` (`stride 4`) |
| **2. انعكاس الصورة دون انعكاس إحداثيات الصناديق** | ثبات الخسارة وتوقع صناديق في الجهة المعاكسة للجسم | تطبيق تكثير عشوائي منفصل على الصورة دون تغليف الصناديق والأقنعة | تغليف المدخلات في `tv_tensors.Image` و`BoundingBoxes` و`Mask` داخل سلسلة `transforms.v2` موحدة |
| **3. ظهور `NaN` في متوسط التجزئة `mIoU`** | فشل بوابة التقييم في الإطارات الخالية من إحدى الفئات النادرة | القسمة المباشرة على اتحاد صفري `0 / 0` للفئة الغائبة | تصفية الفئات ذات الاتحاد الصفري (`union == 0`) قبل أخذ المتوسط والتحقق منها آلياً |
| **4. اختلاف مخرجات `ONNX` عن `PyTorch` في الإنتاج** | انحراف الدرجات أو الصناديق بعد التصدير | تصدير النموذج في وضع `train()` أو عدم مطابقة إصدار العمليات `opset` | إجبار `model.eval()` وفحص الفارق الأقصى `< 1e-4` عبر `onnxruntime.InferenceSession` ضمن بوابة الإطلاق |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `Python` معيارية كاملة جاهزة للتثبيت والاختبار:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع ومكونات الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف حزمة `sdc-t06-p2-det-seg-track` والأمر الطرفي `sdc-det-seg-track`.
- [`starter/sdc_t06_p2_det_seg_track/schemas.py`](starter/sdc_t06_p2_det_seg_track/schemas.py) — عقود `Pydantic v2` الصارمة لتكوين وتقرير البوابة.
- [`starter/sdc_t06_p2_det_seg_track/dataset.py`](starter/sdc_t06_p2_det_seg_track/dataset.py) — مولّد مشاهد الفيديو متعددة المقاييس ومزامنة `transforms.v2` وشرائح تشوهات `cv2`.
- [`starter/sdc_t06_p2_det_seg_track/models.py`](starter/sdc_t06_p2_det_seg_track/models.py) — كاشف `CompactFPNDetector` ومجزئ `CompactUNetSegmenter` وتوثيق `SafeTensors` وتصدير `ONNX Runtime`.
- [`starter/sdc_t06_p2_det_seg_track/tracker.py`](starter/sdc_t06_p2_det_seg_track/tracker.py) — مرشح كالمان سباعي الأبعاد وخوارزمية هنغاريا ومتتبع `ByteTrack` ثنائي المرحلة.
- [`starter/sdc_t06_p2_det_seg_track/evaluator.py`](starter/sdc_t06_p2_det_seg_track/evaluator.py) — حساب `COCO mAP@[0.50:0.95]` (`S/M/L`) و`mIoU` و`Boundary F1` وبوابة الإطلاق.
- [`starter/sdc_t06_p2_det_seg_track/cli.py`](starter/sdc_t06_p2_det_seg_track/cli.py) — واجهة سطر الأوامر (`exit 0` للنجاح و`exit 1` للفشل).

```bash
# تشغيل خط التدريب والتقييم الكامل وبوابة الإطلاق وتوليد ملفات SafeTensors وONNX وتقرير JSON
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 -m sdc_t06_p2_det_seg_track.cli --output-dir /tmp/sdc_t06_p2_artifacts

# تشغيل حزمة اختبارات القبول الآلية
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **مزامنة `transforms.v2` وكشف `FPN COCO mAP`** | 25% | تطابق انعكاس الصورة والصناديق والأقنعة وتحقيق `mAP@[.50:.95] >= 0.45` و`mAP@.50 >= 0.80` عبر `S/M/L` |
| **تجزئة `U-Net` وشرائح تشوهات الكاميرا `cv2`** | 25% | تحقيق `mIoU >= 0.72` آمن من `NaN` و`Boundary F1 >= 0.65` وتقييم شرائح `clean` و`blur` و`low_light` |
| **تتبع الفيديو `ByteTrack` عبر الاحتجاب** | 25% | إنقاذ المسارات المحتجبة في المرحلة الثانية وتحقيق `IDF1 >= 0.82` و`IDSW <= 1` متفوقاً على `SORT` |
| **تطابق `SafeTensors` و`ONNX` وبوابة `CLI` و`pytest`** | 25% | تطابق استعادة `< 1e-6` وتطابق `ONNX Runtime < 1e-4` واجتياز [`tests/test_capstone.py`](tests/test_capstone.py) في `< 4` ثوانٍ وبصفر تحذيرات |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Torchvision Official Docs — `ops` (`FeaturePyramidNetwork` و`batched_nms` و`generalized_box_iou`)](https://docs.pytorch.org/vision/stable/ops.html) — العمليات الهندسية والهرمية المعتمدة لبناء كواشف الأجسام في `PyTorch`.
- [ONNX Runtime Official Documentation](https://onnxruntime.ai/docs/) — تشغيل الرسوم الحسابية المصدّرة والتحقق من التطابق العددي عبر منصات المعالجة المختلفة.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — المعيار الآمن لحفظ واستعادة أوزان النماذج دون مخاطر فك التسلسل في `pickle`.
- [SciPy Official Docs — `scipy.optimize.linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) — خوارزمية التعيين الثنائي الأمثل لربط المسارات والكشوفات في `ByteTrack`.
- [Pydantic v2 Official Documentation](https://docs.pydantic.dev/latest/) — بناء عقود التحقق الصارمة لتقارير وبوابات الإطلاق الإنتاجية.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع اختبارات القبول في [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` في أقل من `4` ثوانٍ ودون أي تحذيرات.
- [ ] نشر حزمة `sdc_t06_p2_det_seg_track` على GitHub مرفقةً بملف التقرير `det_seg_track_report.json` وبصمات `SHA-256` وجدول مقارنة `ByteTrack` مقابل `SORT` وتطابق `ONNX Runtime`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
