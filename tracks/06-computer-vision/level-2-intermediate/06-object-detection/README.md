[⬅️ المحطة السابقة](../../level-1-beginner/05-vision-evaluation-metrics/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-semantic-and-instance-segmentation/README.md)

---

# المحطة 06 — `Object detection` | كشف الأجسام (Object Detection)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/06-object-detection/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المبتدئ — المحطات `01`–`05`](../../level-1-beginner/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/detector_and_nms.py`](examples/detector_and_nms.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في التصنيف البسيط تجيب الشبكة عن سؤال: *ماذا يوجد في الصورة؟*؛ أما **كشف الأجسام (`Object Detection`)** فيجيب عن سؤالين معاً: **ما الفئة (`Class`) وأين تقع بالضبط (`Bounding Box`)** لكل كائن داخل المشهد!  
تولد الكواشف المعتمدة على النوافذ المنزلقة أو المراسي (`Anchors`) عشرات الصناديق المتداخلة حول نفس الكائن؛ وهنا تأتي خوارزمية **كبت القيم غير القصوى (`Non-Maximum Suppression — NMS`)** لاختزال التنبؤات المكررة إلى صندوق واحد دقيق لكل جسم.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ كاشف بالنافذة المنزلقة والمراسي (`Sliding-Window / Anchor Detector`) لإنتاج صناديق مرشحة مع درجات ثقة.
2. فهم مشكلة التكرار المكاني للكواشف وكيف يُنتج الكائن الواحد عدة صناديق متجاورة عالية الثقة.
3. برمجة خوارزمية **`Greedy NMS`** لكل فئة على حدة باستخدام تقاطع على اتحاد الصناديق (`IoU`).
4. التحقق من مطابقة الكشوفات النهائية للصناديق الأرضية (`GT IoU = 1.0`) وقياس زمن الكشف.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار كشف الأجسام من المراسي إلى كبت القيم غير القصوى

```mermaid
flowchart LR
    IMG["24x24 Scene"] --> SW["Sliding Window / Anchor Scorer<br/>Multi-Template Matching"]
    SW --> RAW["Raw Overlapping Proposals<br/>(Score >= Threshold)"]
    RAW --> SORT["Sort by Confidence Descending<br/>(Per Class)"]
    SORT --> NMS["Greedy NMS Loop<br/>Suppress Overlap IoU >= Thresh"]
    NMS --> OUT["Clean Final Detections"]
```

- **لماذا ننفّذ `NMS` لكل فئة بشكل مستقل (`Class-Aware`)؟** لأن وجود شخص يحمل حقيبة يولّد صندوقين متداخلين من فئتين مختلفتين؛ لو قارنّا بينهما لاختفت الحقيبة!
- **حدّ `score_thresh` مقابل `iou_thresh`:** يفلتر `score_thresh` الخلفية مبكراً لتسريع `NMS`، بينما يتحكم `iou_thresh` في مدى السماح بتقارب جسمين من نفس الفئة (مثل سيارات متلاصقة).

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الكشف | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير `NMS` عام غير مميّز للفئات (`Class-Agnostic`) بالخطأ | اختفاء الأجسام المتداخلة من فئات مختلفة (راكب ودراجة) | تجميع التنبؤات حسب `cls` قبل تطبيق `NMS` إلا في حالات خاصة |
| اختيار `iou_thresh` صارم جداً (`0.1`) في مشاهد مزدحمة | حذف أجسام حقيقية متجاورة من نفس الفئة | ضبط `iou_thresh` بين `0.40–0.50` أو استخدام `Soft-NMS` |
| حساب زمن النموذج دون احتساب زمن `NMS` في المشاهد المزدحمة | اختناق خفي في المعالج عند وجود آلاف الصناديق المرشحة | تطبيق تصفية `score_thresh` و`Top-K pre-NMS` قبل الحلقة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — الانتقال من التصنيف إلى التموضع وكشف الأجسام.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — شروحات النوافذ المنزلقة، المراسي (`Anchor Boxes`)، و`NMS`.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تصميم رؤوس الكشف وحساب خسائر التموضع والتصنيف.

### ب) مصادر إضافية مختارة
- [Redmon et al. — You Only Look Once (YOLO)](https://arxiv.org/abs/1506.02640) — الورقة المؤسسة لكشف الأجسام أحادي المرحلة في الوقت الحقيقي.
- [PyTorch Tutorials — TorchVision Object Detection Finetuning](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html) — الدليل التطبيقي لبناء وتقييم كواشف الأجسام الحديثة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Deep Learning for Computer Vision Course](https://www.youtube.com/watch?v=IA3WxTTPXqQ) *(EN)* — *أسس كشف الأجسام ورسم الصناديق المحيطة وتطبيق NMS.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *معماريات كشف الكائنات وتحديد مواقعها بدقة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال كاشف نوافذ منزلقة بمراسي `5×5` على مشهد تركيبي يضم كائنين (`box` و`cross`)، فيولّد مرشحات متداخلة عالية الثقة حول كل جسم ثم يختزلها عبر `Greedy NMS` إلى الكائنين الصحيحين بدقة `IoU = 1.0`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/detector_and_nms.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — كشف الأجسام وخوارزمية `Soft-NMS` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين كثافة النوافذ/المراسي والحاجة إلى `NMS`.
- [ ] التمييز بين `Class-Aware NMS` و`Class-Agnostic NMS`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/detector_and_nms.py`](examples/detector_and_nms.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-vision-evaluation-metrics/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-semantic-and-instance-segmentation/README.md)
