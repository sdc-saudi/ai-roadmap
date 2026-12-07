[⬅️ المحطة السابقة](../07-semantic-and-instance-segmentation/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-ocr-and-document-vision/README.md)

---

# المحطة 08 — `Tracking and video pipelines` | التتبع وخطوط معالجة الفيديو

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/08-tracking-and-video-pipelines/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/iou_video_tracker.py`](examples/iou_video_tracker.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تشغيل كاشف الأجسام على كل إطار فيديو بشكل معزول يعطي مربعات بلا ذاكرة: لا يعرف النظام هل السيارة في الإطار العاشر هي نفسها السيارة الأولى أم مركبة جديدة!  
يحل **تتبع الأجسام المتعددة (`Multi-Object Tracking — MOT`)** هذه الفجوة عبر ربط الكشوفات المتتالية في الزمن (`Data Association`) وتوقع الحركة (`Motion Prediction`) للحفاظ على **معرّف ثابت (`Track ID`)** حتى عند اختفاء الجسم مؤقتاً خلف عائق.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء متنبئ حركة خطي بسرعة ثابتة (`Constant-Velocity Prediction`) لتحديث موقع المسار المتوقع.
2. ربط الكشوفات الجديدة بالمسارات النشطة عبر مصفوفة **`IoU` (`Hungarian-lite Association`)**.
3. إدارة دورة حياة المسار (`Track Lifecycle`: الإنشاء، التحديث، الصمود المؤقت عبر `max_missed`، ثم الإنهاء).
4. منع **تبدّل المعرّفات (`ID Switches`)** عند اختفاء جسم في إطار واحد وعودته في الإطار التالي.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التتبع عبر إطارات الفيديو

```mermaid
flowchart LR
    DETS["Frame t Detections"] --> ASSOC["Bipartite IoU Matching"]
    PRED["Predict Next Box<br/>(Constant Velocity vx, vy)"] --> ASSOC
    ASSOC -- "Matched" --> UPD["Update Position + Velocity<br/>missed = 0"]
    ASSOC -- "Unmatched Track" --> MISS["missed += 1<br/>Delete if > max_missed"]
    ASSOC -- "Unmatched Detection" --> NEW["Spawn New Track ID"]
```

- **لماذا التوقع الحركي ضروري قبل المطابقة؟** إذا تحرك الجسم بسرعة واختفى لإطار واحد، فالموقع القديم في الإطار `t-2` قد لا يتداخل مع موقعه في `t`؛ أما التنبؤ بالسرعة `(vx, vy)` فيحرك الصندوق للموقع الجديد فتنجح مطابقة `IoU`.
- **دور `max_missed`:** يوازن بين استمرارية المسار (صمود مؤقت أمام الاحتجاب) وتراكم المسارات الشبحية المنتهية.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الفيديو | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| مطابقة الصناديق دون التنبؤ بالسرعة (`Zero-Velocity`) | فشل الربط للأجسام السريعة أو عند سقوط إطار واحد (`ID Switch`) | تطبيق مرشح حركة (`Kalman / Constant Velocity`) قبل حساب `IoU` |
| إنشاء مسار مؤكد من أول كشف ضوضائي عابر | تضخم عدّاد الكائنات بالضوضاء العابرة | اشتراط حد أدنى من الإصابات المتتالية (`min_hits >= 2`) قبل التثبيت |
| إبقاء `max_missed` مرتفعاً جداً (`30` إطاراً) بدون إعادة تحقق | مسارات شبحية تتجول في المشهد وتلتصق بأجسام مختلفة | موازنة `max_missed` مع معدل الإطارات (`FPS`) وحجم الحركة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — فهم الانتقال من النماذج الثابتة إلى خطوط المعالجة المتتابعة.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — معالجة التسلسلات الزمنية ومفاهيم الربط المكاني في الفيديو.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تنظيم تدفق البيانات في خطوط استدلال متسلسلة.

### ب) مصادر إضافية مختارة
- [Bewley et al. — SORT (Simple Online and Realtime Tracking)](https://arxiv.org/abs/1602.00763) — المعمارية الكلاسيكية للتتبع السريع باستخدام التنبؤ الحركي وربط `IoU`.
- [Zhang et al. — ByteTrack](https://arxiv.org/abs/2110.06864) — منهجية ربط الكشوفات منخفضة الثقة أيضاً لتقليل انقطاع المسارات عند الاحتجاب.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *قراءة إطارات الفيديو وتتبع الكائنات عبر الزمن.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *تحليل الحركة وتوقع المسارات في تسلسلات الفيديو.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل المثال متتبّع `IoUMotionTracker` على تسلسل فيديو من `6` إطارات يتحرك فيها جسمان في اتجاهين متعاكسين، مع محاكاة احتجاب كامل للجسم الأول في الإطار `3`، ويثبت بقاء المعرّفين `[1, 2]` بصفر تبديل معرّفات (`0 ID Switches`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/iou_video_tracker.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التتبع وخطوط معالجة الفيديو (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تتبع كيفية حساب وتحديث متجه السرعة `(vx, vy)` عند كل كشف متطابق.
- [ ] فهم تأثير `iou_thresh` و`max_missed` على ثبات المعرّفات وتقليل التبدلات.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/iou_video_tracker.py`](examples/iou_video_tracker.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-semantic-and-instance-segmentation/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-ocr-and-document-vision/README.md)
