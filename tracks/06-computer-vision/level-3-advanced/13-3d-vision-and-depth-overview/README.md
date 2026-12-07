[⬅️ المحطة السابقة](../12-pose-estimation-and-action-recognition/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-multimodal-vision-language-models/README.md)

---

# المحطة 13 — `3D vision and depth overview` | مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/13-3d-vision-and-depth-overview/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pinhole_stereo_depth.py`](examples/pinhole_stereo_depth.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في القيادة الذاتية والروبوتات والواقع المعزز، معرفة موقع السيارة في الصورة الثنائية لا تكفي؛ بل يجب تحديد **العمق (`Depth Z`) والإحداثيات ثلاثية الأبعاد `(X, Y, Z)`** بالأمتار!  
تبدأ الرؤية ثلاثية الأبعاد من **نموذج الكاميرا ذات الثقب (`Pinhole Camera Model`)** ومعاملاتها الداخلية `(fx, fy, cx, cy)`، ثم تستخدم **الرؤية المجسمة (`Stereo Vision`)** لحساب التفاوت الأفقي (`Disparity d`) بين الكاميرا اليسرى واليمنى واستعادة العمق عبر المثلثات `Z = (f · B) / d`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. إسقاط نقطة ثلاثية الأبعاد `(X, Y, Z)` إلى إحداثيات بكسل `(u, v)` عبر نموذج `Pinhole` ثم استعادتها عكسياً (`Backprojection`).
2. فهم العلاقة العكسية بين **التفاوت (`Disparity d`)** والعمق **`Z` (`Z = f·B / d`)**: كلما اقترب الجسم زاد تفاوته الأفقي.
3. تنفيذ خوارزمية **مطابقة الكتل المجسمة (`Stereo SAD Block Matching`)** عبر نافذة `3×3` على زوج صور مصحّح (`Rectified`).
4. التحقق من التطابق الدقيق للتفاوت والعمق بالأمتار دون مكتبات خارجية.

---

## 3. الشرح المفاهيمي والتقني المركز

### من الإسقاط المنظوري إلى استعادة العمق بالتفاوت المجسم

```mermaid
flowchart LR
    P3D["3D Point (X, Y, Z)"] --> PIN["Pinhole Intrinsics<br/>u = fx*(X/Z)+cx"]
    STEREO["Rectified Left & Right Pair"] --> SAD["3x3 SAD Block Matching<br/>Find Best Horizontal Disparity d"]
    SAD --> DEPTH["Triangulate Depth<br/>Z = (fx * Baseline) / d"]
    DEPTH --> BACK["Backproject (u, v, Z) -> (X, Y, Z)"]
```

- **لماذا تتطلب المطابقة المجسمة نسيجاً بصرياً (`Texture`)؟** في الحائط الأبيض الأملس تتطابق كل الرقع المتجاورة بدرجة `SAD = 0` فيستحيل تمييز التفاوت؛ لذا يعتمد المهندسون على نوافذ أكبر أو استدلال عصبي (`RAFT-Stereo` / تقدير العمق الأحادي `Depth Anything`).
- **حدّ الدقة مع المسافة:** لأن $\Delta Z \propto Z^2 / (f \cdot B)$، تتناقص دقة التقدير المجسم تربيعياً مع البعد، ويزيد توسيع خط الأساس `Baseline B` دقة المسافات البعيدة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأنظمة ثلاثية الأبعاد | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل مطابقة أفقية على كاميرتين غير معايرتين أو غير مصحّحتين (`Unrectified`) | عدم وجود النقطة المقابلة على نفس الصف الأفقي وفشل البحث كلياً | معايرة الكاميرتين وتصحيحهما (`Stereo Rectification`) أولاً |
| تمرير `disparity = 0` مباشرة لمعادلة العمق | قسمة على صفر وظهور قيم `inf` للنقاط اللانهائية | تجاهل أو وسم البكسلات ذات `d == 0` كخلفية بعيدة غير محددة |
| استخدام `SAD` الخام عند اختلاف سطوع الكاميرتين | فشل المطابقة الكامل لصالح مناطق عشوائية متقاربة الشدة | طرح متوسط الرقعة (`Zero-Mean SAD`) أو استخدام `Census / NCC` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — فهم الانتقال من الصور المسطحة إلى تمثيلات الفضاء والعمق.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — أساسيات التمثيل المكاني والإسقاط في الرؤية الحاسوبية.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التعامل مع الشبكات التي تتوقع خرائط العمق المستمرة.

### ب) مصادر إضافية مختارة
- [OpenCV Docs — Depth Map from Stereo Images](https://docs.opencv.org/4.x/dd/d53/tutorial_py_depthmap.html) — الشرح التطبيقي لحساب التفاوت والعمق من زوج الصور المجسمة.
- [Middlebury Stereo Vision Evaluation](https://vision.middlebury.edu/stereo/) — المعيار البحثي المرجعي لمقارنة خوارزميات تقدير التفاوت والعمق.


### ج) شروحات فيديو مختارة (YouTube)
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *مبادئ الهندسة ثلاثية الأبعاد وتقدير العمق من الصور.*
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *معايرة الكاميرا وحساب التباين والبعد المكاني.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال نموذج الكاميرا ذات الثقب لإسقاط نقطة ثلاثية الأبعاد واستعادتها بدقة تامة، ثم يولّد زوج صور مجسماً بتفاوت `5` بكسلات ويستعيد التفاوت والعمق (`12.0` متر) باستخدام مطابقة كتل `SAD 3×3`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/pinhole_stereo_depth.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مطابقة `Zero-Mean SAD` ضد تغيّر سطوع الكاميرا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم معنى المعاملات الداخلية `fx, fy, cx, cy` وكيفية التحويل بين `2D` و`3D`.
- [ ] اشتقاق علاقة التناسب العكسي بين التفاوت `d` والعمق `Z`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/pinhole_stereo_depth.py`](examples/pinhole_stereo_depth.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-pose-estimation-and-action-recognition/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-multimodal-vision-language-models/README.md)
