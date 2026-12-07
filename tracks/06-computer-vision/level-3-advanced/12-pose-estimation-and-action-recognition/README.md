[⬅️ المحطة السابقة](../11-vision-transformers/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-3d-vision-and-depth-overview/README.md)

---

# المحطة 12 — `Pose estimation and action recognition` | تقدير وضعية الجسم والتعرف على الأفعال

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/12-pose-estimation-and-action-recognition/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — محولات الرؤية (ViT)](../11-vision-transformers/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pose_angles_and_actions.py`](examples/pose_angles_and_actions.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في تطبيقات اللياقة البدنية الذكية، السلامة المهنية، والتفاعل الحركي، لا يكفي رسم صندوق حول الشخص؛ بل نحتاج إلى تمثيل **الهيكل العظمي (`Skeleton Keypoints`)** مثل الكتف والمرفق والمعصم والورك والركبة والكاحل.  
تحويل النقاط ثنائية الأبعاد إلى **زوايا مفاصل هندسية (`Joint Angles`)** عبر حساب المثلثات يعطي ميزات ثابتة أمام تغيّر طول الشخص وموقعه، ويسمح لآلة حالة زمنية بالتعرّف على الأفعال (`Action Recognition`) وعدّ التكرارات بدقة عالية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب الزاوية الداخلية عند أي مفصل بين ثلاث نقاط مفصلية (`A - B - C`) باستخدام الجداء النقطي (`Dot Product`).
2. تصنيف الوضعية اللحظية (`standing`، `squat_down`، `arms_raised`) من زوايا الركبة والمرفق وارتفاع المعصم.
3. بناء عدّاد تكرارات زمني (`Temporal State Machine`) يلتقط الانتقال الكامل `standing → squat_down → standing`.
4. حماية الحسابات المثلثية من أخطاء الفاصلة العائمة بتقييد `cos(theta)` ضمن `[-1.0, 1.0]`.

---

## 3. الشرح المفاهيمي والتقني المركز

### من النقاط المفصلية إلى تصنيف الفعل عبر الزمن

```mermaid
flowchart LR
    KP["2D Skeleton Keypoints<br/>Shoulder · Elbow · Wrist · Hip · Knee · Ankle"] --> ANG["Joint Angle Trigonometry<br/>arccos((v1·v2) / (|v1||v2|))"]
    ANG --> STATE["Per-Frame Pose Classifier<br/>standing / squat_down / arms_raised"]
    STATE --> SM["Temporal Repetition Counter<br/>Complete Cycle = +1 Rep"]
```

- **لماذا الزوايا أفضل من الإحداثيات الخام؟** لأن إحداثيات `(x, y)` تتغير بتقريب الكاميرا أو تحرك الشخص أفقياً، بينما زاوية الركبة (`~95°` في القرفصاء و`~175°` في الوقوف) تظل متقاربة عبر مختلف الأشخاص والمسافات.
- **ملاحظة نظام إحداثيات الصورة:** في الصور الرقمية ينمو المحور `y` للأسفل، لذا فإن ارتفاع المعصم فوق الكتف يعني `wrist.y < shoulder.y`.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في تحليل الحركة | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير ناتج `cos_theta = 1.0000000002` مباشرة إلى `math.acos` | توقف البرنامج بخطأ `ValueError: math domain error` | تقييد القيمة دائماً عبر `max(-1.0, min(1.0, cos_theta))` |
| عدّ التكرار فور هبوط زاوية الركبة مرة واحدة دون اشتراط العودة | احتساب هزة مفصل عابرة أو وقوف متذبذب كعدة تكرارات | استخدام آلة حالة (`State Machine`) مع نافذة تنعيم زمني (`Hysteresis`) |
| إغفال حالة تطابق نقطتين (متجه طوله صفر) عند اختفاء مفصل | خطأ قسمة على صفر (`ZeroDivisionError`) | التحقق من `mag1 < 1e-9 or mag2 < 1e-9` أو درجة ثقة المفصل أولاً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — فهم التنبؤ بالإحداثيات المكانية (`Keypoint Regression`) في الرؤية.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — استخراج النقاط المفصلية وتحليل التسلسلات الزمنية للأفعال.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — بناء مصنفات التسلسل الزمني وحساب الخسائر المكانية.

### ب) مصادر إضافية مختارة
- [Cao et al. — OpenPose: Realtime Multi-Person 2D Pose Estimation](https://arxiv.org/abs/1812.08008) — الورقة المرجعية لربط النقاط المفصلية في الوقت الحقيقي.
- [Google MediaPipe — Pose Landmarker Guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) — الدليل التطبيقي لبنية مفاصل الجسم الثلاثة والثلاثين (`33`) على الأجهزة الطرفية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *حساب نقاط المفاصل والزوايا الهندسية لتقدير الوضعية.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *التعرف على الأفعال البشرية عبر تسلسلات الإطارات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محلّل وضعية يحسب زوايا الركبة والمرفق عبر `6` إطارات، ويميز بين الوقوف والقرفصاء ورفع الذراعين، ثم يعدّ تكراري قرفصاء مكتملين بدقة بالغة وبلا مكتبات خارجية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/pose_angles_and_actions.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تقدير وضعية الجسم وعدّ تكرارات الذراعين (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب الزاوية المثلثية بين ثلاثة مفاصل وحماية الدالة من أخطاء التقريب والصفر.
- [ ] فهم تصميم آلة الحالة الزمنية لمنع التكرارات الكاذبة عند حدود الزاوية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/pose_angles_and_actions.py`](examples/pose_angles_and_actions.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-vision-transformers/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-3d-vision-and-depth-overview/README.md)
