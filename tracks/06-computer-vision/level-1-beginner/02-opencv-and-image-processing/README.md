[المحطة السابقة: صيغ الصور والعمليات على البكسلات](../01-image-formats-and-pixel-operations/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md)

---

# المحطة 02 — `OpenCV and image processing` | مكتبة OpenCV ومعالجة الصور

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/02-opencv-and-image-processing/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` معادلات الالتفاف القابل للفصل والترشيح الثنائي والهندسة الإسقاطية + `45 د` مختبر `cv2`/`scipy`/`Pillow` + `30 د` تحدي المتعلّم `# TODO` لبناء كاشف قناع عيوب مقاوم للإضاءة + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 01 — صيغ الصور والعمليات على البكسلات](../01-image-formats-and-pixel-operations/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/opencv_filters_and_morph.py`](examples/opencv_filters_and_morph.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_opencv_processing_checkpoint.py`](tests/test_opencv_processing_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يقع كثير من مهندسي الذكاء الاصطناعي في فخ استدعاء نموذج عميق ضخم (`50M+` معامل) لحل مشكلات هندسية حتمية يمكن لمكتبة **`OpenCV`** حلّها على المعالج المركزي (`CPU`) في أقل من `5` ملي ثانية بدقة `100%` وقابلية تفسير كاملة: مثل فحص عيوب الأسطح الصناعية تحت إضاءة غير متجانسة، أو تقويم بطاقة هوية/فاتورة مائلة بالمنظور قبل تمريرها إلى محرّك `OCR`! وفي المقابل، يؤدي سوء استخدام المرشحات الكلاسيكية — مثل تمرير نواة التفاف ثنائية كثيفة بدلاً من التفكيك القابل للفصل، أو استخدام `GaussianBlur` حين يلزم الحفاظ على الحواف الحادة، أو تقدير مصفوفة التشاكل الإسقاطي (`Homography`) بالمربعات الصغرى دون `RANSAC` — إلى بطء حاد، وطمس معالم دقيقة، وانهيار كارثي أمام أقل نسبة من التطابقات الشاذة.

تقدّم هذه المحطة مختبراً تطبيقياً كاملاً باستخدام **`cv2`** و**`numpy`** و**`scipy`** و**`Pillow`**:
- **الالتفاف الثنائي وتسريع النوى القابلة للفصل (`O(k^2)` إلى `O(2k)`):** تفكيك نواة غاوس `15x15` عبر التحليل للقيم المفردة (`scipy.linalg.svd`) وإثبات أن رتبتها واحد ($\sigma_2/\sigma_1 < 10^{-6}$)، ثم مقارنة **`cv2.sepFilter2D`** مع **`cv2.filter2D`** بتطابق عددي `< 1e-4` وتسريع قياسي حقيقي على `CPU`.
- **مرشح غاوس مقابل المرشح الثنائي الحافظ للحواف (`cv2.bilateralFilter`) وكشف `Canny`:** إثبات أن المرشحين يزيلان ضوضاء المناطق المسطحة بكفاءة، لكن `bilateralFilter` يتفوّق بفارق كبير في الحفاظ على حدة الحواف (`Scharr Edge Retention`) و`PSNR` ويهيئ لخوارزمية **`cv2.Canny`** عالية الدقة والاستدعاء.
- **الفحص المورفولوجي وتحديد العيوب (`Top-Hat` + `Opening` + `connectedComponentsWithStats`):** إثبات فشل عتبة `Otsu` الشاملة تحت تدرّج الإضاءة، مقابل عزل `4/4` عيوب سطحية بدقة موقع `< 2px` وإزالة بقع الضوضاء في بضع ملي ثانية على `CPU`.
- **الهندسة الإسقاطية ونقاط `ORB` وتقويم `RANSAC Homography`:** إمالة بطاقة فحص بالمنظور، استخراج نقاط **`cv2.ORB_create`** ومطابقتها عبر **`BFMatcher`** مع حقن `25%` تطابقات شاذة عمداً، وإثبات انهيار المربعات الصغرى (`method=0`) مقابل استرداد **`cv2.findHomography(..., cv2.RANSAC)`** وتقويم البطاقة عبر **`cv2.warpPerspective`**، مع قياس أثر الاستيفاء (`INTER_AREA` مقابل `INTER_LINEAR` و`INTER_CUBIC` و`INTER_NEAREST`) لمنع التعرّج الترددي (`Aliasing`) عند التصغير.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تنقية الضوضاء قبل كشف الحواف والقياسات** | **`cv2.bilateralFilter` (أو `Non-Local Means` للصور الساكنة) لحفظ الحواف** | استخدم `cv2.GaussianBlur` أو `cv2.sepFilter2D` عندما تكون الأولوية للسرعة القصوى أو إنشاء هرم صور (`Image Pyramid`) | تطبيق نواة تفاف كثيفة `filter2D` على نواة غاوس كبيرة قابلة للفصل |
| **فحص عيوب صناعية تحت إضاءة متغيرة** | **`MORPH_TOPHAT` / `MORPH_BLACKHAT` + `Otsu` + `MORPH_OPEN` + `connectedComponentsWithStats`** | انتقل إلى نموذج تجزئة عميق (`YOLO-Seg` / `SAM`) فقط عندما تتنوع الخلفيات والأنسجة العشوائية ولا تنطبق فرضية التباين المحلي | تطبيق عتبة ثابتة (`t = 127`) أو `Otsu` شاملة على سطح مائل الإضاءة |
| **تقويم مستندات وبطاقات مائلة قبل `OCR`** | **`ORB`/`AKAZE` + `BFMatcher` + `cv2.findHomography(..., cv2.RANSAC)` + `warpPerspective`** | استخدم كاشف زوايا عميق (`DocTR` / `UVDoc`) عند وجود ثني غير مستوٍ للورقة | استخدام `findHomography(..., method=0)` بلا `RANSAC` أمام أي ضوضاء في المطابقة |
| **تصغير الصور وتكبيرها** | **`cv2.INTER_AREA` للتصغير و`cv2.INTER_CUBIC` أو `INTER_LINEAR` للتكبير** | استخدم `INTER_NEAREST` حصراً لأقنعة التجزئة الفئوية (`Class Masks`) لعدم خلق فئات وسيطة كاذبة | تصغير صور عالية التردد عبر `INTER_NEAREST` أو `INTER_LINEAR` مما يولّد أنماط مواريه (`Moiré Aliasing`) |

> **متى لا تستخدم `OpenCV` الكلاسيكي وتنتقل إلى التعلّم العميق؟**
> يتفوّق خط `OpenCV` الكلاسيكي (`Top-Hat + Opening + RANSAC`) على شبكة عميقة ذات `50M` معامل عندما تكون بيئة التصوير مضبوطة الهندسة والسطح (خطوط إنتاج، فحص لوحات إلكترونية، تقويم قوالب مستندات معروفة)؛ لأنه يعمل في `< 5ms` على `CPU` بلا بيانات تدريب أو بطاقة `GPU`. لكن **لا تعتمد على `Canny` والمورفولوجيا وحدها في المشاهد المفتوحة غير المضبوطة** (مثل تمييز المشاة في الشارع أو تشخيص أمراض متعددة الأشكال مع تغيّر الزوايا والأنسجة الطبيعية)؛ ففي تلك الحالات تتفوّق الشبكات الالتفافية ومحولات الرؤية بفارق حاسم.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["صورة خام بضوضاء أو منظور"] --> SEP["التفاف قابل للفصل SVD<br/>تخفيض الكلفة O(k^2) إلى O(2k)"]
    RAW --> BIL["ترشيح ثنائي bilateralFilter<br/>حفظ الحواف + كشف Canny"]
    RAW --> TOP["فتح وقبعة علوية Top-Hat<br/>إزالة تدرج الإضاءة وعزل العيوب"]
    RAW --> ORB["نقاط ORB + تقدير RANSAC<br/>حساب مصفوفة Homography H"]
    ORB --> WARP["تقويم warpPerspective<br/>وتصغير مانع للتعرج INTER_AREA"]
```

### 1. الالتفاف الثنائي المتقطع والتفكيك القابل للفصل (`Separable Convolution`)

يُعرَّف الالتفاف الثنائي المتقطع بين صورة $I$ ونواة التفاف $K$ بأبعاد $(2r+1)\times(2r+1)$ بالمعادلة:

$$(I * K)[y, x] = \sum_{u=-r}^{r} \sum_{v=-r}^{r} I[y - u,\; x - v] \, K[u + r,\; v + r]$$

إذا كانت رتبة نواة الالتفاف تساوي `1` (مثل نواة غاوس أو نواة سوبل)، فإن التحليل للقيم المفردة (`SVD`) يكتبها كجداء خارجي لمتجهين $K = \mathbf{u}\mathbf{v}^\top$، فينقسم الالتفاف إلى تمريرتين أحاديتي البعد (أفقية ثم رأسية):

$$(I * K) = (I * \mathbf{v}^\top) * \mathbf{u}, \qquad \text{Speedup} = \frac{k^2}{2k} = \frac{k}{2}$$

فمثلاً لنواة `15×15` تهبط عمليات الضرب لكل بكسل من `225` إلى `30` عملية فقط (تسريع نظري `7.5×`) بتطابق عددي تام.

### 2. المرشح الثنائي الحافظ للحواف (`Bilateral Filter`)

يضرب المرشح الثنائي الوزن المكاني الغاوسي في وزن لوني يقمع دمج البكسلات الواقعة على جانبي حافة حادة:

$$I_{\text{bilat}}(p) = \frac{1}{W_p} \sum_{q \in \Omega(p)} G_{\sigma_s}(\|p - q\|) \; G_{\sigma_r}(|I(p) - I(q)|) \; I(q)$$

حيث $G_{\sigma_s}$ يضبط الجوار المكاني و$G_{\sigma_r}$ يضبط حساسية فرق السطوع؛ فعند الحواف الكبيرة يقترب $G_{\sigma_r}$ من الصفر فتبقى الحافة حادة بينما تُنعَّم المناطق المسطحة بالكامل.

### 3. الهندسة الإسقاطية ومصفوفة التشاكل (`Homography` و`RANSAC`)

تربط مصفوفة التشاكل الإسقاطي $H \in \mathbb{R}^{3\times 3}$ (بثماني درجات حرية حتى عامل قياس $s \ne 0$) بين نقطتين متناظرتين على سطح مستوٍ في الإحداثيات المتجانسة:

$$s \, \tilde{\mathbf{x}}' = H \, \tilde{\mathbf{x}}, \qquad \tilde{\mathbf{x}} = \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \quad \tilde{\mathbf{x}}' = \begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix}$$

تُقدّر `RANSAC` المصفوفة $H$ باختيار عينات عشوائية متكررة من `4` أزواج نقاط وحساب عدد المتوافقين (`Inliers`) الذين يقل خطأ إعادة إسقاطهم عن عتبة $\tau$ (مثلاً `3.0 px`)، ثم تعيد صقل $H$ على المتوافقين فقط فتعزل التطابقات الشاذة بالكامل.

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نواة التفاف غير مطبّعة** | تبييض شامل للصورة أو تغيّر غير مبرر في السطوع المتوسط | عدم تساوي مجموع عناصر نواة الالتفاف التنعيمية مع `1.0` | قسمة النواة دائماً على `kernel.sum()` قبل استدعاء `filter2D` أو `sepFilter2D` |
| **2. فشل `Otsu` تحت إضاءة متدرجة** | عزل نصف الصورة المضيء بالكامل كجسم واحد (`fg_ratio > 0.40`) | تطبيق عتبة شاملة واحدة على خلفية غير متجانسة الإضاءة | طرح الخلفية البطيئة بعملية `MORPH_TOPHAT` قبل `Otsu` أو استخدام `adaptiveThreshold` |
| **3. انهيار التقويم أمام تطابقات شاذة** | التواء البطاقة المقوّمة وتجاوز خطأ الزوايا `20 px` رغم دقة الكشف | تقدير `findHomography(..., method=0)` الحساس لأي نقطة شاذة واحدة | إلزام `cv2.RANSAC` مع ضبط `ransacReprojThreshold` بين `2.0` و`4.0` بكسل |
| **4. أنماط مواريه عند التصغير** | خطوط متموجة وتشوّه شديد في النصوص والأنماط الدقيقة | استخدام `INTER_NEAREST` أو `INTER_LINEAR` لتصغير صورة بنسبة كبيرة | استخدام `cv2.INTER_AREA` دائماً عند التصغير (التكامل المساحي المانع للتعرّج) |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية المدمجة (`image/png`)** التي تقارن `Gaussian` مقابل `Bilateral` و`Canny`، وعزل العيوب عبر `Top-Hat + Opening`، وتقويم البطاقة عبر `ORB + RANSAC`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/opencv_filters_and_morph.py --out /tmp/sdc_t06_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_opencv_processing_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيقات رسمية
- [OpenCV Official Tutorial — Smoothing Images (Gaussian, Bilateral & Separable Filters)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_filtering/py_filtering.markdown) — الدليل الرسمي للمرشحات المكانية والترشيح الثنائي الحافظ للحواف.
- [OpenCV Official Tutorial — Feature Matching + RANSAC Homography](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_feature2d/py_feature_homography/py_feature_homography.markdown) — شرح عملي لمطابقة النقاط وتقدير مصفوفة التشاكل الإسقاطي عبر `RANSAC`.
- [OpenCV Official Tutorial — Canny Edge Detection](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_canny/py_canny.markdown) — تفصيل مراحل كاشف `Canny` من التدرجات إلى قمع غير العظمى والعتبة المزدوجة.
- [OpenCV Official Tutorial — Morphological Transformations](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_morphological_ops/py_morphological_ops.markdown) — مرجع التآكل والتمدد والفتح والإغلاق وعمليات `Top-Hat` و`Black-Hat`.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — But What Is a Convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) *(EN — الحدس الرياضي والبصري الدقيق لعملية الالتفاف الثنائي ومعالجة الصور)*.
- [Computerphile — Canny Edge Detector](https://www.youtube.com/watch?v=sRFM5IEqR2w) *(EN — تفكيك عملي لمراحل كاشف Canny ومقارنته بتدرجات Sobel)*.
- [First Principles of Computer Vision — Computing Homography | Image Stitching](https://www.youtube.com/watch?v=l_qjO4cM74o) *(EN — اشتقاق الهندسة الإسقاطية وحساب مصفوفة Homography بدقة جامعية من جامعة كولومبيا)*.

---

[المحطة السابقة: صيغ الصور والعمليات على البكسلات](../01-image-formats-and-pixel-operations/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md)
