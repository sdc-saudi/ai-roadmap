[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-opencv-and-image-processing/README.md)

---

# المحطة 01 — `Image formats and pixel operations` | صيغ الصور والعمليات على البكسلات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/01-image-formats-and-pixel-operations/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + image basics` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pixel_and_netpbm_lab.py`](examples/pixel_and_netpbm_lab.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

كل خوارزمية رؤية حاسوبية — من كشف الأجسام البسيط إلى محولات الرؤية — تبدأ في النهاية من **مصفوفة أرقام ثنائية أو ثلاثية الأبعاد** تمثل شدة البكسلات وقنواتها اللونية.  
فهم البنية الداخلية للصورة (`Height × Width × Channels`)، والفروق العملية بين فضاءات الألوان (`RGB` و`BGR` و`Grayscale` و`HSV`)، وكيفية ترميز الصورة وحفظها بدون فقدان (`PPM/PGM` أو `PNG`) يمنع أخطاء صامتة شهيرة مثل قلب القنوات اللونية أو تجاوز النطاق الرقمي (`uint8 Overflow`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تمثيل الصورة الرقمية كمصفوفة ثنائية/ثلاثية الأبعاد وتنفيذ تحويل **السطوع الرمادي (`BT.601 Luminance`)** بدقة.
2. التحويل من فضاء **`RGB`** إلى **`HSV`** لفصل الصبغة اللونية (`Hue`) عن شدة الإضاءة (`Value`) عند تتبع الألوان.
3. حساب **المدرج التكراري (`Histogram`)** لقنوات الألوان وتطبيق عمليات البكسل النقطية (`Contrast & Brightness Clamping`).
4. كتابة مرمّز ومفكّك تشفير ثنائي خالص لصيغتي **`PPM (P6)`** و**`PGM (P5)`** والتحقق من التطابق الحرفي بعد الاسترجاع (`Lossless Round-Trip`).

---

## 3. الشرح المفاهيمي والتقني المركز

### تدفق التمثيل والتحويل اللوني والترميز

```mermaid
flowchart LR
    RGB["RGB Matrix (H × W × 3)"] --> GRAY["Luminance Grayscale<br/>0.299R + 0.587G + 0.114B"]
    RGB --> HSV["HSV Colorspace<br/>Hue · Saturation · Value"]
    RGB --> PPM["Binary PPM (P6) Encoder"]
    PPM --> DEC["PPM Decoder -> Exact Match"]
    GRAY --> HIST["4-Bin Histogram & Contrast Clamp"]
```

- **لماذا نستخدم `0.299R + 0.587G + 0.114B` بدلاً من المتوسط الحسابي؟** لأن العين البشرية أكثر حساسية للضوء الأخضر ثم الأحمر ثم الأزرق، لذا يلتقط الوزن المعياري (`BT.601`) التباين الحقيقي بدقة أعلى.
- **ميزة `HSV` أمام تغيّر الإضاءة:** تتغير قيم `R, G, B` معاً عند الظل أو الإضاءة الساطعة، بينما يبقى مكون `Hue` ثابتاً نسبياً مما يسهّل عزل الأجسام الملونة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأنظمة البصرية | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الخلط بين ترتيب **`RGB`** و**`BGR`** (الافتراضي في `OpenCV`) | تدهور دقة النموذج المدرب على `RGB` بصمت دون رفع أي خطأ برمجي | توحيد تحويل الألوان عند حدود القراءة والتوثيق الصريح لترتيب القنوات |
| جمع أو ضرب قيم `uint8` دون تقييد (`Clamp [0, 255]`) | التفاف القيم (`Overflow`) وتحوّل المناطق المضيئة لبقع سوداء فجأة | الحساب بصيغة `float` ثم استدعاء `clamp(0, 255)` قبل التحويل النهائي |
| تدريب نماذج كشف العيوب بضغط `JPEG` عالي الفقدان | ظهور تشوهات مربعية (`Blocking Artifacts`) يفسرها النموذج كعيوب حقيقية | الاعتماد على صيغ غير فاقدة (`PNG`، `PPM/PGM`) في البيانات المرجعية الحساسة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — المدخل التطبيقي لفهم الصور كموترات رقمية ومعالجة البكسلات قبل النمذجة.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المفاهيمي لتمثيل الصور والقنوات اللونية في الشبكات البصرية.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التعامل العملي مع أبعاد الصور والموترات وتحويلاتها في بايثون.

### ب) مصادر إضافية مختارة
- [Netpbm Format Specification (PPM / PGM)](https://netpbm.sourceforge.net/doc/ppm.html) — المرجع القياسي لصيغ الصور الخام ثنائية البايت والنصية.
- [OpenCV Docs — Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html) — الشرح الرسمي للتحويل بين `RGB/BGR` و`Grayscale` و`HSV`.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *مقدمة عملية لفهم البكسلات والألوان وتمثيل الصور رقمياً.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *أسس تمثيل الصور كمنظومات رقمية للمعالجة البصرية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يُنشئ التطبيق صورة تركيبية ملونة بأبعاد `16×16` تضم سماءً متدرجة ومربعاً أحمر وشريطاً أخضر، ثم يحولها للرمادي و`HSV`، ويحسب المدرج التكراري للقنوات، ويختبر دورة ترميز وفك ترميز كاملة لصيغتي `PPM (P6)` و`PGM (P5)` بمكتبات Python القياسية فقط.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/pixel_and_netpbm_lab.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — صيغ الصور والعمليات على البكسلات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين أبعاد الصورة `(H, W, C)` وقنوات اللون وحساب الإضاءة الرمادية.
- [ ] التمييز بين فضاء `RGB` وفضاء `HSV` ومتى يُفضّل كل منهما.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/pixel_and_netpbm_lab.py`](examples/pixel_and_netpbm_lab.py) وإتمام [`assignment.md`](assignment.md).

---

[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-opencv-and-image-processing/README.md)
