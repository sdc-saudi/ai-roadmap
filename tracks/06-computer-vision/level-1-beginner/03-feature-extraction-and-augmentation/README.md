[⬅️ المحطة السابقة](../02-opencv-and-image-processing/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-image-classification-basics/README.md)

---

# المحطة 03 — `Feature extraction and augmentation` | استخراج الميزات وتكثير البيانات (Augmentation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/03-feature-extraction-and-augmentation/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — مكتبة OpenCV ومعالجة الصور](../02-opencv-and-image-processing/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hog_and_augmentation.py`](examples/hog_and_augmentation.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

لا تعتمد نماذج الرؤية الحاسوبية الموثوقة على قيم البكسلات الخام المنفصلة لأن أي تغيّر طفيف في الإضاءة أو الإزاحة يغيّر كل رقم في المصفوفة.  
بدلاً من ذلك، نحوّل الصور إلى **تمثيلات متينة لاتجاهات الحواف مثل `HOG (Histograms of Oriented Gradients)`**، ونوسّع بيانات التدريب عبر **تكثير البيانات (`Data Augmentation`)** مثل القلب والقص وتغيير الإضاءة والقطع الجزئي (`Cutout`) لرفع قدرة التعميم ومنع الحفظ الأعمى.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء واصف سمات **`HOG-lite`** عبر حساب تدرجات البكسل وتجميعها في خلايا و`9` خانات زاوية مع تطبيع `L2`.
2. تنفيذ خط تكثير بيانات حتمي يشمل القلب الأفقي، القص وإعادة التحجيم، التعديل الضوئي، و`Cutout`.
3. قياس ثبات واصف `HOG` أمام تغيّر الإضاءة مقابل حساسيته العالية لاختلاف هندسة الشكل (`Vertical` مقابل `Horizontal / Diagonal`).
4. تجنّب أخطاء تكثير البيانات الشائعة مثل تطبيق التكثير على بيانات الاختبار أو قلب صور تفقد معناها.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار استخراج سمات HOG وتكثير البيانات

```mermaid
flowchart LR
    IMG["Input 24x24 Grayscale"] --> AUG["Augmentation Pipeline<br/>Flip · Crop · Brightness · Cutout"]
    AUG --> GRAD["Gradients (Gx, Gy)<br/>Magnitude & Angle [0, 180)"]
    GRAD --> CELL["8x8 Cells -> 9-Bin Histogram"]
    CELL --> NORM["L2 Block Normalization<br/>81-Dim Feature Vector"]
```

- **لماذا يُطبّع متجه `HOG` بمعيار `L2`؟** لأن تطبيع المتجه في كل خلية/كتلة يلغي أثر الضرب الخطي في شدة الإضاءة؛ فإذا خفتت الإضاءة إلى `65%` يتغير مقدار التدرج بنفس النسبة، ويعود بعد التطبيع مطابقاً تقريباً.
- **موازنة `Cutout`:** حجب مربع صغير من الصورة يجبر المصنف على عدم الاعتماد على ميزة وحيدة واضحة بل استكشاف بقية أجزاء الجسم.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأداء والتدريب | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تطبيق تكثير البيانات قبل تقسيم `Train / Validation` | تسرب النسخ المحوّرة لنفس الصورة إلى التحقق وتضخّم الدقة الكاذب | تقسيم الصور الأصلية أولاً ثم تطبيق التكثير داخل مجموعة التدريب فقط |
| تطبيق قلب أفقي أعمى على النصوص أو إشارات المرور (`Left/Right`) | قلب معنى الفئة نفسها وإرباك التسميات | تقييد `Horizontal Flip` بالمهام المتناظرة دلالياً فقط |
| تغيير الإضاءة والتباين بقيم متطرفة تطمس الحواف | فقدان المعالم الأساسية وتكوّن عينات ضوضائية تضر التدريب | ضبط نطاقات واقعية للتكثير (`±20%` إضاءة) ومراقبة العينات بصرياً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Torchvision Docs — Transforming and Augmenting Images](https://docs.pytorch.org/vision/stable/transforms.html) — الدليل الرسمي لأحدث تحويلات الصور وتكثيرها في `PyTorch`.
- [scikit-image — HOG Feature Extraction Guide](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html) — استخلاص الخصائص البصرية وتكبير البيانات لتعزيز تعميم نماذج الرؤية.

### ب) مصادر إضافية مختارة
- [scikit-image — Histogram of Oriented Gradients (HOG)](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html) — شرح تطبيقي مفتوح المصدر لخوارزمية HOG لاستخلاص الخصائص البصرية مع شيفرة Python عملية.
- [Torchvision Docs — Transforming and Augmenting Images](https://docs.pytorch.org/vision/stable/transforms.html) — الدليل الرسمي لأحدث تحويلات الصور وتكثيرها في `PyTorch`.


### ج) شروحات فيديو مختارة (YouTube)
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *مقرر ستانفورد المتكامل في الرؤية الحاسوبية وكشف الكائنات ومحولات الرؤية.*
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *تطبيق التحويلات الهندسية واللونية على الصور.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن التطبيق بين أشكال هندسية بأبعاد `24×24` باستخدام واصف `HOG` ذي `81` بُعداً، ويثبت عملياً أن تشابه `Cosine` مع نسخة مُعدّلة الإضاءة يبقى أعلى من `0.99` بينما ينخفض بشدة أمام الخطوط الأفقية والمائلة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/hog_and_augmentation.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — استخراج الميزات وتكثير البيانات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم خطوات حساب `HOG` من التدرجات إلى تجميع الخانات والتطبيع.
- [ ] التمييز بين التكثير الهندسي (`Flip / Crop`) والتكثير الضوئي (`Brightness / Cutout`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/hog_and_augmentation.py`](examples/hog_and_augmentation.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-opencv-and-image-processing/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-image-classification-basics/README.md)
