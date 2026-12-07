[⬅️ المحطة السابقة](../01-image-formats-and-pixel-operations/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-feature-extraction-and-augmentation/README.md)

---

# المحطة 02 — `OpenCV and image processing` | مكتبة OpenCV ومعالجة الصور

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/02-opencv-and-image-processing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — صيغ الصور والعمليات على البكسلات](../01-image-formats-and-pixel-operations/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/opencv_filters_and_morph.py`](examples/opencv_filters_and_morph.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

قبل تمرير أي صورة إلى نموذج التعلّم العميق أو استخراج السمات الهندسية، تحتاج الصورة غالباً إلى **تنقية الضوضاء، إبراز الحواف، وعزل الأجسام عن الخلفية**.  
تُعد عمليات **الالتفاف الثنائي (`2D Convolution`)، مرشح غاوس (`Gaussian Blur`)، كشف الحواف (`Sobel`)، العتبة التلقائية (`Otsu Thresholding`)، والعمليات المورفولوجية (`Erosion / Dilation / Opening`)** حجر الأساس في مكتبة `OpenCV` وكل خط رؤية كلاسيكي أو هجين.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق **الالتفاف المكاني (`2D Convolution`)** مع معالجة الحواف (`Replicate Padding`) وبناء نواة **`Gaussian Blur`** موزونة.
2. حساب تدرجات الحواف الأفقية والرأسية عبر مرشح **`Sobel (Gx, Gy)`** واستنتاج شدة الحافة الكلية.
3. إيجاد العتبة المثلى آلياً عبر خوارزمية **`Otsu`** لتعظيم التباين بين فئتي الجسم والخلفية.
4. تنظيف الأقنعة الثنائية (`Binary Masks`) باستخدام التآكل والتمدد والفتح المورفولوجي لإزالة النقاط الشاذة.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار معالجة الصور الكلاسيكي وتنظيف الأقنعة

```mermaid
flowchart LR
    RAW["Noisy Grayscale Image"] --> BLUR["Gaussian Blur 3x3<br/>تخفيف الضوضاء"]
    BLUR --> SOB["Sobel Gx / Gy<br/>قياس شدة الحواف"]
    BLUR --> OTSU["Otsu Auto-Threshold<br/>فصل ثنائي تلقائي"]
    OTSU --> OPEN["Morphological Opening<br/>Erode -> Dilate لإزالة النقاط"]
```

- **لماذا نُنعّم الصورة قبل كشف الحواف؟** لأن المشتقة المكانية (`Sobel`) تضخّم الضوضاء عالية التردد، لذا فإن تمرير `Gaussian Blur` خفيف قبلها يثبّت الحواف الحقيقية.
- **قوة `Morphological Opening`:** التآكل (`Erosion`) يمحو البقع الصغيرة المنفصلة تماماً بينما يقلّص الجسم الرئيسي قليلاً، ثم يعيد التمدد (`Dilation`) الجسم الرئيسي لحجمه دون عودة البقع الزائلة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في المعالجة | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير نواة التواء غير مطبّعة (لا يساوي مجموعها `1.0`) في التنعيم | تغيّر إجمالي سطوع الصورة أو تشبعها للأبيض | قسمة عناصر نواة غاوس دائماً على مجموعها الكلي قبل التطبيق |
| اختيار عتبة ثنائية ثابتة (`t = 127`) لجميع ظروف الإضاءة | فشل العزل التام عند تغير إضاءة الكاميرا أو الظلال | استخدام عتبة **`Otsu`** التلقائية أو العتبة التكيفية (`Adaptive Threshold`) |
| استخراج حدود الكائنات من القناع قبل تنظيفه مورفولوجياً | عدّ بقع الضوضاء الصغيرة كأجسام مستقلة في المخرجات | تطبيق `Opening` (للضوضاء البيضاء) أو `Closing` (لسد الثقوب السوداء) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — فهم الالتفاف والترشيح البصري عملياً قبل الانتقال للشبكات العصبية.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — أساسيات الالتفاف المكاني وكشف الحواف ومرشحات `Sobel`.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تمثيل المرشحات والالتفاف كعمليات موترية منظمة.

### ب) مصادر إضافية مختارة
- [OpenCV Docs — Image Processing in OpenCV](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html) — الدليل الرسمي للتنعيم وكشف الحواف والعتبات والعمليات المورفولوجية.
- [Stanford CS231n — Convolutional Filters & Edge Intuition](https://cs231n.github.io/convolutional-networks/) — الربط بين مرشحات معالجة الصور الكلاسيكية وطبقات الالتفاف العميقة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *دورة شاملة لمعالجة الصور والمرشحات باستخدام OpenCV.*
- [3Blue1Brown — But What Is a Convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) *(EN)* — *الشرح الرياضي والحدسي لمرشحات الالتفاف ومعالجة الصور.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال نواة غاوس ثنائية الأبعاد، والالتفاف المكاني، وكاشف حواف `Sobel`، وعتبة `Otsu` التلقائية، والفتح المورفولوجي لإزالة `3` بقع ضوضائية منفصلة حول مربع `10×10` بدقة `100%`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/opencv_filters_and_morph.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مكتبة OpenCV ومعالجة الصور (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم دور التبطين (`Padding`) ونواة الالتفاف المطبّعة في الحفاظ على أبعاد وسطوع الصورة.
- [ ] التمييز بين `Opening` (إزالة النتوءات) و`Closing` (ملء الفجوات الداخلية).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/opencv_filters_and_morph.py`](examples/opencv_filters_and_morph.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-image-formats-and-pixel-operations/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-feature-extraction-and-augmentation/README.md)
