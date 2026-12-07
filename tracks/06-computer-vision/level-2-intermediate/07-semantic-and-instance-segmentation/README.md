[⬅️ المحطة السابقة](../06-object-detection/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-tracking-and-video-pipelines/README.md)

---

# المحطة 07 — `Semantic and instance segmentation` | التجزئة الدلالية وتجزئة الكائنات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/07-semantic-and-instance-segmentation/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — كشف الأجسام](../06-object-detection/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/segmentation_and_instances.py`](examples/segmentation_and_instances.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

بينما يرسم كاشف الأجسام مستطيلاً تقريبياً حول الكائن، تذهب **التجزئة (`Segmentation`)** إلى مستوى البكسل الواحد: فهي تصنّف كل بكسل بدقة فائقة في الصورة.  
يكمن الفرق الجوهري بين **التجزئة الدلالية (`Semantic Segmentation`)** و**تجزئة الكائنات (`Instance Segmentation`)** في أن الأولى تعطي جميع السيارات نفس المعرّف الدلالي (`vehicle = 2`)، بينما تفصل الثانية بين `سيارة 1` و`سيارة 2` ككائنين مستقلين بالمساحة والموقع.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء قناع **التجزئة الدلالية** بتصنيف كل بكسل إلى فئته (`sky = 0`، `road = 1`، `vehicle = 2`).
2. تقييم جودة القناع الدلالي عبر مقياس **`mIoU` (Mean Intersection-over-Union)** لكل فئة.
3. تحويل فئة دلالية واحدة إلى **أقنعة كائنات منفصلة (`Instance Masks`)** باستخدام خوارزمية البحث بالعرض **`BFS Connected Components`**.
4. استخراج المساحة والصندوق المحيط الدقيق لكل كائن مكتشف.

---

## 3. الشرح المفاهيمي والتقني المركز

### الفرق بين التجزئة الدلالية وتجزئة الكائنات

```mermaid
flowchart LR
    IMG["20x20 RGB Road Scene"] --> SEM["Semantic Classifier<br/>Pixel Map {0: Sky, 1: Road, 2: Vehicle}"]
    SEM --> MIOU["Evaluate Class IoU & mIoU"]
    SEM --> BFS["BFS Connected Components<br/>on Class 2 (Vehicle)"]
    BFS --> INST["Instance #1 (25 px) & Instance #2 (25 px)<br/>+ Tight Bounding Boxes"]
```

- **متى تكفي التجزئة الدلالية ومتى نحتاج تجزئة الكائنات؟** لتحديد مساحة الطريق أو السماء (`Stuff`) تكفي التجزئة الدلالية، أما لعدّ المركبات أو حساب تباعدها (`Things`) فتجب تجزئة الكائنات.
- **الاتصال الرباعي مقابل الثماني (`4-Connected vs 8-Connected`):** في الاتصال الرباعي لا يتصل البكسل قطرياً؛ لذا يفصل الأجسام المتقاربة قطرياً، بينما يدمجها الاتصال الثماني.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأنظمة البصرية | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حساب `mIoU` بتجاهل الفئات الغائبة أو قسمة صفرية غير محمية | أخطاء `ZeroDivisionError` أو تشوّه متوسط الفئات | معالجة حالة `union == 0` بوضوح أو استبعاد الفئات غير الموجودة |
| الاعتماد على التجزئة الدلالية وحدها لعدّ الأجسام المتلامسة | عدّ سيارتين متجاورتين كجسم واحد ضخم | استخدام `Instance Segmentation` (`Mask R-CNN` / `SAM`) أو فصل المسافة |
| تمرير أقنعة متداخلة دون إزالة البقع الصغيرة | توليد عشرات الكائنات الوهمية من بكسلات ضوضائية | فرض عتبة مساحة دنيا (`min_area`) أو تطبيق فتح مورفولوجي أولاً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — التطبيق العملي للتجزئة الدلالية وبناء الأقنعة وحساب `mIoU`.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — معماريات التجزئة (`U-Net`، التلافيف المنقولة، وفقدان التجزئة).
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — العمل مع موترات الأقنعة متعددة الفئات وحساب الخسارة البكسلية.

### ب) مصادر إضافية مختارة
- [Ronneberger et al. — U-Net Paper](https://arxiv.org/abs/1505.04597) — المعمارية المرجعية للتجزئة الدلالية الدقيقة عبر الوصلات التخطية.
- [He et al. — Mask R-CNN](https://arxiv.org/abs/1703.06870) — الورقة المرجعية لتجزئة الكائنات (`Instance Segmentation`).


### ج) شروحات فيديو مختارة (YouTube)
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *التجزئة الدلالية وتجزئة الكائنات على مستوى كل بكسل.*
- [freeCodeCamp.org — Deep Learning for Computer Vision Course](https://www.youtube.com/watch?v=IA3WxTTPXqQ) *(EN)* — *تمثيل الأقنعة البصرية وقياس مؤشر IoU.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينشئ التطبيق مشهداً ملوناً `20×20` للسماء والطريق ومركبتين، ويحسب `mIoU` الدلالي، ثم يشغّل خوارزمية `BFS` لفصل فئة المركبات إلى `Instance #1` و`Instance #2` مع استخراج مساحتهما وصناديقهما المحيطة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/segmentation_and_instances.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التجزئة الدلالية وتجزئة الكائنات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بدقة بين `Semantic Segmentation` و`Instance Segmentation`.
- [ ] فهم آلية حساب `mIoU` ودور البحث بالعرض (`BFS`) في وسم المكونات المتصلة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/segmentation_and_instances.py`](examples/segmentation_and_instances.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-object-detection/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-tracking-and-video-pipelines/README.md)
