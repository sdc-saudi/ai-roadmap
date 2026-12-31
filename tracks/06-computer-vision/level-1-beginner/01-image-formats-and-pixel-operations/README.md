[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md)

---

# المحطة 01 — `Image formats and pixel operations` | صيغ الصور والعمليات على البكسلات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/01-image-formats-and-pixel-operations/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` هندسة تخطيط الموترات ووسوم `EXIF` ومعادلة غاما `sRGB` + `35 د` مختبر `Pillow`/`OpenCV`/`PyTorch` + `20 د` تحدي المتعلّم `# TODO` لتعريض الصورة في الفضاء الخطي + `15 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [محطة صفر: بايثون](../../../../00-station-zero/02-python/README.md) · [الجبر الخطي للذكاء الاصطناعي](../../../../00-station-zero/11-linear-algebra-for-ai/README.md) · [المسار 03 — التعلّم العميق](../../../03-deep-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pixel_and_netpbm_lab.py`](examples/pixel_and_netpbm_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_image_formats_checkpoint.py`](tests/test_image_formats_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تبدأ معظم الأعطال الصامتة في أنظمة الرؤية الحاسوبية الإنتاجية قبل استدعاء أول طبقة عصبية أصلاً: قراءة صورة عبر `OpenCV` بترتيب **`BGR uint8 (H, W, C)`** وتمريرها مباشرة إلى نموذج مُدرَّب على **`RGB float32 (B, C, H, W)`** لا يرفع أي استثناء برمجي، لكنه يقلب اللون الأحمر والأزرق ويُسقط دقة التصنيف والكشف بصمت! والأسوأ منه **قاتل اتجاه `EXIF` الصامت (`EXIF Orientation Tag 6`)**: إذ تحفظ كاميرات الهواتف البكسلات الخام بالعرض مع وسم دوران `90°` في ترويسة `JPEG`، فيقرؤها التحميل الساذج مقلوبة فتنهار نسب الأبعاد وتتبعثر الصناديق المحيطة (`IoU = 0.0`). كما أن حساب المتوسط أو تغيير الحجم مباشرة في فضاء **`sRGB`** غير الخطي يُظلم الألوان الوسطية بأكثر من `50%` مقارنةً بالمزج الفيزيائي في الضوء الخطي.

تستبدل هذه المحطة أي أمثلة مصفوفية بدائية بهندسة حقيقية باستخدام **`Pillow`** و**`cv2`** و**`torch`** و**`numpy`**:
- **مقارنة تخطيط الذاكرة والقنوات (`BGR` مقابل `RGB` و`BCHW`):** تحويل من `uint8 (H, W, 3)` إلى موتر `torch.float32 (1, 3, H, W)` مطبّع بإحصاءات `ImageNet` مع فرض التلاصق `.contiguous()`، وقياس الانزياح الصامت عند خلط `BGR` مع `RGB` مع إثبات استرجاع مطابق للصفر (`roundtrip_err == 0`).
- **إعادة إنتاج قاتل `EXIF` الصامت (`Tag 274 = 6`):** توليد ملف `JPEG` حقيقي في الذاكرة بوسم دوران `90°` مع عقارب الساعة، وإثبات كيف يقلب التحميل الساذج الشكل من `(96, 160)` إلى `(160, 96)` ويهدم تداخل الصندوق المحيط (`IoU < 0.10`) بينما يعيد **`PIL.ImageOps.exif_transpose`** الهندسة والصندوق بدقة (`IoU >= 0.90`).
- **دالة غاما `sRGB` (`IEC 61966-2-1`) مقابل الضوء الخطي (`Linear Light`):** إثبات رياضي وعملي أن متوسط `50/50` الساذج بين الأسود والأبيض في `sRGB` يعطي `0.50` أي `21.4%` سطوعاً فيزيائياً فقط (تعتيم `57.2%`!) بينما يعطي المزج الخطي `0.7354` في `sRGB`.
- **ثبات فضاءي `CIELAB` و`HSV` أمام الظلال + استعادة التباين عبر `cv2.createCLAHE`:** قياس انزياح اللون تحت تدرّج ظل شديد ومضاعفة التباين المحلي والإنتروبيا على وثائق فحص منخفضة التباين.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **قراءة الصور من المستخدمين والهواتف** | **`PIL.ImageOps.exif_transpose(Image.open(path)).convert("RGB")`** | استخدم `torchvision.io.decode_image(..., apply_exif_orientation=True)` أو `cv2.imread(..., IMREAD_COLOR)` مع تحويل فوري `COLOR_BGR2RGB` في خطوط `C++` فائقة السرعة | تمرير مخرج `cv2.imread` أو `IMREAD_IGNORE_ORIENTATION` مباشرة إلى النموذج دون فحص `EXIF` وترتيب القنوات |
| **التحويل لموترات `PyTorch`** | **`float32` ضمن `[0, 1]` بصيغة `(B, C, H, W)` متلاصقة `.contiguous()` مع تطبيع `ImageNet`** | استخدم `bfloat16`/`float16` داخل سياق `torch.amp.autocast` فقط على البطاقات الرسومية | ترك الموتر غير متلاصق بعد `.permute(2, 0, 1)` قبل تمريره إلى عمليات تتطلب `.view()` |
| **تعديل الإضاءة وتباين الوثائق والصور الطبية** | **`cv2.createCLAHE` على قناة الإضاءة `L*` في `CIELAB` أو الرمادي** | استخدم تسوية التباين الشاملة فقط عندما تكون الإضاءة متجانسة تماماً عبر المشهد | تطبيق `equalizeHist` الشامل على صور ذات ظلال محلية أو تضخيم ضوضاء الخلفية بحد قص `clipLimit` مفرط |
| **تخزين بيانات التدريب المرجعية** | **`PNG` (غير فاقد) أو `WebP Lossless` للعيوب الدقيقة و`JPEG q>=90` للتصنيف العام** | استخدم `TIFF 16-bit` للتصوير الطبي والاستشعار الفضائي | إعادة حفظ مجموعات التدريب بصيغة `JPEG` منخفضة الجودة (`q < 75`) مما يزرع مربعات ضغط كاذبة |

> **متى لا تستخدم `cv2.createCLAHE` أو معادلة المدرج التكراري؟**
> **لا تستخدم `CLAHE` كخطوة معالجة عامة قبل نماذج التصنيف أو الكشف الحديثة المدرّبة مسبقاً (`DINOv2` أو `ConvNeXt` أو `SigLIP`) على صور طبيعية جيدة الإضاءة!** لأن `CLAHE` يكسر التوزيع اللوني والضوئي الذي تعلّمه النموذج ويضخّم ضوضاء المستشعر في المناطق المسطحة المظلمة (مثل السماء الليلية أو الخلفيات السوداء)، مما يولّد حوافاً وهمية. احصر `CLAHE` في مجالات التباين المنهار مثل الوثائق الممسوحة، الأشعة الطبية، وكاميرات الفحص الصناعي منخفضة التباين.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    FILE["ملف JPEG مع وسم EXIF Tag 6"] --> EXIF["PIL ImageOps exif_transpose<br/>تصحيح الاتجاه والهندسة"]
    EXIF --> COLOR["تحويل لوني موحد RGB<br/>ومقارنة BGR وCIELAB وHSV"]
    COLOR --> GAMMA["فك غاما IEC 61966-2-1<br/>عمليات في الضوء الخطي"]
    COLOR --> CLAHE["تحسين التباين المحلي<br/>cv2.createCLAHE"]
    COLOR --> TENSOR["موترات PyTorch float32<br/>BCHW متلاصقة ومطبعة"]
```

### 1. تحويل غاما القياسي `IEC 61966-2-1` (`sRGB` مقابل الضوء الخطي)

تُخزَّن صور `JPEG` و`PNG` القياسية بتشفير `sRGB` غير خطي لتخصيص دقة بتّات أعلى للظلال التي تتحسسها العين البشرية. ولإجراء أي مزج ضوئي أو تغيير حجم فيزيائي سليم يجب فك التشفير إلى الشدة الخطية $C_{\text{lin}} \in [0, 1]$ أولاً:

$$C_{\text{lin}} = \begin{cases} \dfrac{C_{\text{sRGB}}}{12.92}, & C_{\text{sRGB}} \le 0.04045 \\[8pt] \left(\dfrac{C_{\text{sRGB}} + 0.055}{1.055}\right)^{2.4}, & C_{\text{sRGB}} > 0.04045 \end{cases}$$

وبعد إنجاز المزج الخطي نُعيد التشفير إلى `sRGB` عبر الدالة العكسية:

$$C_{\text{sRGB}} = \begin{cases} 12.92 \, C_{\text{lin}}, & C_{\text{lin}} \le 0.0031308 \\[8pt] 1.055 \, C_{\text{lin}}^{1/2.4} - 0.055, & C_{\text{lin}} > 0.0031308 \end{cases}$$

بالتعويض في مزيج `50/50` بين الأسود ($0$) والأبيض ($1$): يعطي المتوسط الساذج في `sRGB` قيمة $0.50$، لكن شدتها الفيزيائية هي $((0.50 + 0.055)/1.055)^{2.4} \approx 0.214$ فقط، أي نصف السطوع الحقيقي! بينما يوافق السطوع الفيزيائي $0.50$ قيمة $C_{\text{sRGB}} \approx 0.7354$.

### 2. تطبيع الموترات القياسي وتخطيط الذاكرة `(B, C, H, W)`

تنتقل الصورة من ترتيب القنوات المتشابك `HWC` إلى ترتيب القنوات المستقل `CHW` متبوعاً بالتطبيع القياسي لكل قناة $c \in \{R, G, B\}$:

$$\tilde{X}_{c, y, x} = \frac{X_{c, y, x} / 255 - \mu_c}{\sigma_c}, \qquad \mu = (0.485,\; 0.456,\; 0.406), \quad \sigma = (0.229,\; 0.224,\; 0.225)$$

وعملياً يغيّر استدعاء `.permute(2, 0, 1)` الخطوات (`Strides`) فقط دون إعادة ترتيب البايتات في الذاكرة، لذا يصبح `is_contiguous() == False` إلى أن نستدعي `.contiguous()`.

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انقلاب قنوات `BGR` مقابل `RGB`** | صور زرقاء مائلة للبرتقالي وتراجع صامت `5%–15%` في الدقة دون خطأ برمجي | تمرير مخرج `cv2.imread` (`BGR`) مباشرة إلى نموذج مدرّب على `Pillow` (`RGB`) | توحيد بوابة القراءة عبر `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` أو `Pillow` دائماً |
| **2. تجاهل وسم `EXIF Orientation`** | تدوير `90°` في صور الجوال وانهيار `IoU` لصناديق الكشف إلى `~0.0` | قراءة البكسلات الخام دون تطبيق وسم التوجيه `Tag 274` في ترويسة `JPEG` | استدعاء `PIL.ImageOps.exif_transpose(img)` فوراً بعد `Image.open` وقبل أي استدلال |
| **3. التعتيم في فضاء `sRGB` غير الخطي** | تحوّل الحواف الدقيقة والنصوص الرفيعة إلى رمادي داكن عند التصغير أو المزج | أخذ المتوسط الحسابي لقيم `sRGB` مباشرة بدلاً من التحويل للضوء الخطي | تطبيق `srgb_to_linear` قبل الدمج أو المزج ثم العودة عبر `linear_to_srgb` |
| **4. تفاقم ضوضاء الخلفية مع `CLAHE`** | ظهور حبيبات مزعجة وتقسيمات مربعية في الخلفيات المسطحة المظلمة | رفع `clipLimit` فوق `4.0` أو تصغير `tileGridSize` أكثر من اللازم | ضبط `clipLimit` بين `2.0` و`3.5` واختبار الأثر على صور فحص حقيقية قبل الدمج |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية المدمجة (`image/png`)** التي تقارن انقلاب `BGR`، وكارثة `EXIF Tag 6` قبل وبعد الإصلاح، ومنحنى `sRGB` مقابل الضوء الخطي، واستعادة التباين عبر `CLAHE`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/pixel_and_netpbm_lab.py --out /tmp/sdc_t06_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_image_formats_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيقات رسمية
- [Pillow Official Docs — `ImageOps` Module (`exif_transpose`)](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html) — المرجع الرسمي لمعالجة وسم اتجاه `EXIF` وعمليات البكسل القياسية في بايثون.
- [OpenCV Official Tutorial — Changing Colorspaces (`BGR` / `HSV` / `CIELAB`)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_colorspaces/py_colorspaces.markdown) — الدليل الرسمي لمكتبة `OpenCV` حول التحويل بين فضاءات الألوان وعزل الأجسام تحت تغيّر الإضاءة.
- [scikit-image — Local & Adaptive Histogram Equalization (`CLAHE`)](https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_equalize.html) — مقارنة بصرية ورياضية بين التسوية الشاملة والتسوية المحلية محدودة التباين.
- [Pillow Official Handbook — Image Modes, Bands & Pixel Memory](https://pillow.readthedocs.io/en/stable/handbook/concepts.html) — مرجع تخطيط الأوضاع اللونية والبايتات والصيغ غير الفاقدة والفاقدة.

### شروحات فيديو مختارة (YouTube)
- [Computerphile — Colourspaces (JPEG Pt0)](https://www.youtube.com/watch?v=LFXN9PiOGtY) *(EN — شرح بصري ممتاز لسبب وجود فضاءات ألوان متعددة وفصل الإضاءة عن الصبغة اللونية)*.
- [Computerphile — JPEG 'files' & Colour (JPEG Pt1)](https://www.youtube.com/watch?v=n_uNPbdenRs) *(EN — تفكيك صيغة JPEG وترويسات الملفات والتقليص اللوني والآثار الجانبية للضغط)*.
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN — تطبيق عملي مباشر لقراءة الصور وتحويل القنوات والعمل مع مصفوفات البكسلات)*.

---

[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md)
