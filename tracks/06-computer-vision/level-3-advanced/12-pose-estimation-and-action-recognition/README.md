[المحطة السابقة: محولات الرؤية (ViT)](../11-vision-transformers/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md)

---

# المحطة 12 — `Pose estimation and action recognition` | التدفق البصري وتقدير وضعية الجسم والتعرف على الأفعال

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/12-pose-estimation-and-action-recognition/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل `HF_HUB_OFFLINE=1`) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` اشتقاق معادلة التدفق البصري وخرائط الحرارة الغاوسية ومقاييس `PCK`/`OKS` وكتل `(2+1)D` + `75 د` مختبر `Farneback`/`PyrLK` وشبكة تقدير المفاصل بطبقات `GroupNorm` وتدقيق تسرب تقسيم الفيديو وذاكرة البث المحدودة + `45 د` تحدي المتعلّم `# TODO` لبناء مقياس `OKS` وانتقاء الإطارات الموجه بالحركة + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 11 — محولات الرؤية (`ViT`)](../11-vision-transformers/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pose_angles_and_actions.py`](examples/pose_angles_and_actions.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_pose_action_checkpoint.py`](tests/test_pose_action_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تقدير وضعية الجسم والتعرّف على الأفعال في الفيديو الحقيقي لا يبدآن من إحداثيات جاهزة مسبقاً، بل من **بكسلات متحركة عبر الزمن** تواجه ثلاثة تحديات هندسية متشابكة:
1. **استخراج الحركة من البكسلات (التدفق البصري `Optical Flow`):** تقدير متجهات السرعة الكثيفة عبر **`cv2.calcOpticalFlowFarneback`** وتتبع المعالم المتفرقة عبر **`cv2.calcOpticalFlowPyrLK`** والتحقق من اتساق اتجاهها ومقدارها مع الإزاحة الحركية الحقيقية للأطراف.
2. **تقدير النقاط المفصلية بالخرائط الحرارية الغاوسية (`2D Gaussian Heatmaps`):** لماذا تتفوق الشبكات التي تتنبأ بخرائط حرارية مكانية `K×H_m×W_m` مع فك التشفير عبر `Soft-Argmax` أو تنقيح القمة المحلي على الانحدار الخطي المباشر لإحداثيات `(x, y)`؟ لأن الخريطة الحرارية تحافظ على التماثل المكاني الالتفافي (`Spatial Equivariance`) وتتعامل بسلاسة مع تعدد الافتراضات، ثم تُقاس دقتها بمعيارَي **`PCK@0.15`** و**`COCO OKS`**.
3. **التعرف على الأفعال بشبكات `(2+1)D` ومنع تسرب تقسيم نفس الفيديو وتضخم الذاكرة:** تفكيك الالتفاف ثلاثي الأبعاد المكلف إلى **التفاف مكاني `Conv2d` متبوع بالتفاف زمني `Conv1d`** مع **`GroupNorm`** (لحتمية التدريب عبر المعالجات)، ومقارنة المعاينة المنتظمة بالمعاينة **الموجهة بطاقة التدفق البصري (`Motion-Guided Sampling`)**، وكشف **فخ تسرب تقسيم الإطارات من نفس الفيديو (`Same-Video Split Leakage`)** حيث يحفظ النموذج خلفية الغرفة بدلاً من الفعل، ثم ضمان استهلاك ذاكرة ثابت $O(W)$ في البث المستمر عبر **`collections.deque(maxlen=W)`**.

### مصفوفة القرار الهندسي (أواخر 2026): معماريات تحليل الحركة والفيديو

| مهمة الفيديو في الإنتاج | الخيار المعماري الموصى به (2026) | السبب الهندسي الحاسم | الفخ الشائع الواجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تقدير وضعية الجسم الفوري (`Real-Time Pose`)** | **`RTMPose` / `YOLO11-Pose` / `ViTPose` بخرائط حرارية أو تمثيل `SimCC`** | دقة تحت-بكسل عالية وسرعة بث حقيقية على الأجهزة الطرفية مع مقياس `OKS` | الانحدار المباشر لإحداثيات `(x, y)` من طبقة `MLP` مسطّحة يفقد الترابط المكاني |
| **تصنيف الأفعال القصيرة على خوادم محدودة** | **شبكات مفككة `(2+1)D` أو `SlowFast` مع معاينة موجهة بالحركة** | تضاعف اللاخطية مقارنة بالتفاف `3D Conv` مع كلفة أسهل للتدريب والتقاط ذروة الفعل | المعاينة المنتظمة الخشنة التي تهدر الإطارات على فترات السكون قبل الفعل وبعده |
| **تقييم نماذج الفيديو من كاميرات ثابتة** | **تقسيم صارم مجموع بمعرّف الفيديو والكاميرا (`Video/Camera-Grouped Split`)** | يمنع النموذج من حفظ لون الجدار أو زاوية الإضاءة الخاصة بكل كاميرا | تقسيم الإطارات عشوائياً من نفس الفيديو مما ينفخ دقة التحقق بمقدار `+20%` إلى `+65%` زائفاً |

> **متى تستخدم الهيكل العظمي (`Skeleton Pose`) ومتى تستخدم الفيديو المباشر (`RGB + Flow / (2+1)D`)؟**
> اعتمد على **الهيكل العظمي** عندما يكون الفعل محدداً بهندسة المفاصل حصراً (التمارين الرياضية، السلامة المهنية، لغة الإشارة) لتفادي تشويش الخلفية والملابس؛ واعتمد على **الفيديو المباشر `(2+1)D` أو `VideoMAE`** عندما يتطلب الفعل تفاعلاً مع أدوات أو أجسام محيطة لا يظهرها الهيكل العظمي وحده.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    VID["مقطع فيديو 12 إطاراً ثلاثي القنوات"] --> FLOW["تدفق بصري Farneback وPyrLK وحساب طاقة الحركة"]
    VID --> POSE["شبكة خرائط حرارية GroupNorm لستة مفاصل وقياس PCK وOKS"]
    FLOW --> SAMP["معاينة موجهة بطاقة الحركة مقابل المعاينة المنتظمة"]
    SAMP --> ACT["مصنّف أفعال مفكك (2+1)D مع تدقيق تسرب الفيديو ومخزن حلقي deque"]
```

### 1. معادلة ثبات السطوع في التدفق البصري (`Brightness Constancy`)

بافتراض ثبات شدة سطوع النقطة المتحركة خلال فاصل زمني قصير $I(x+dx, y+dy, t+dt) = I(x, y, t)$ وبالتقريب الخطي لمتسلسلة تايلور، نحصل على معادلة القيد الأساسية للتدفق البصري التي تحلها طريقتا **Lucas-Kanade** و**Farneback**:

$$I_x u + I_y v + I_t = 0, \qquad u = \frac{dx}{dt}, \quad v = \frac{dy}{dt}$$

### 2. الخرائط الحرارية الغاوسية ومقياس تشابه المفاصل (`COCO OKS`)

يُمثّل كل مفصل حقيقي $(x_k, y_k)$ بخريطة حرارية غاوسية ثنائية الأبعاد $H_k(x, y) = \exp\!\left(-\frac{(x - x_k)^2 + (y - y_k)^2}{2\sigma^2}\right)$، ويُقيّم الأداء بمقياس `PCK@alpha` (نسبة المفاصل ضمن مسافة $\alpha \cdot L$) ومقياس **`OKS`** المرجّح بمقياس الشخص $s$ ومعامل التفاوت الخاص بكل مفصل $\kappa_i$:

$$\text{OKS} = \frac{\sum_{i=1}^{K} \exp\!\left(-\frac{d_i^2}{2\, s^2\, \kappa_i^2}\right) \delta(v_i > 0)}{\sum_{i=1}^{K} \delta(v_i > 0)}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخم وهمي في دقة تصنيف الأفعال (`+40%` إلى `+65%`)** | دقة تحقق تتجاوز `95%` وانهيار كامل عند تشغيل كاميرا جديدة | تقسيم الإطارات عشوائياً بحيث تظهر إطارات من **نفس الفيديو** في التدريب والتحقق | فرض التقسيم المجموع بمعرّف الفيديو والكاميرا (`GroupKFold` على `video_id`) مع طرح الإطار المرجعي للحركة |
| **2. انهيار إحداثيات المفاصل نحو مركز الصورة** | `PCK@0.15 < 0.30` وتجمع التوقعات قرب المركز رغم هبوط خسارة `MSE` | استخدام `Soft-Argmax` بدرجة حرارة منخفضة على خريطة واسعة يغلب عليها الصفر دون إشراف إحداثي أو تنقيح قمة | الجمع بين خسارة الخريطة الحرارية وإشراف `Soft-Argmax` أو فك التشفير عبر `argmax` مع تنقيح كتلة `3×3` حول القمة |
| **3. فقدان الأفعال القصيرة داخل مقاطع طويلة** | تذبذب دقة التصنيف كلما طال زمن السكون في بداية ونهاية المقطع | المعاينة المنتظمة الثابتة تسقط إطارات ذروة الفعل | المعاينة الموجهة بطاقة التدفق البصري (`Motion-Guided Sampling`) لالتقاط الإطارات الأغنى بالحركة |
| **4. نفاد الذاكرة (`OOM`) بعد ساعات من البث المباشر** | نمو استهلاك `RAM` خطياً مع عدد الإطارات المستقبَلة $O(T)$ | تكديس الإطارات داخل قائمة `list.append` غير محدودة | حصر النافذة الزمنية في مخزن حلقي ثابت الحجم `collections.deque(maxlen=W)` بذاكرة ثابتة $O(W)$ |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: حقل التدفق البصري الكثيف `Farneback` بنظام ألوان `HSV` مع مسارات `PyrLK` المتفرقة، وتراكب الخرائط الحرارية الغاوسية المتنبأ بها مع الهيكل العظمي ومقياسي `PCK`/`OKS`، ومخطط مقارنة طاقة المعاينة الموجهة بالحركة وفجوة تسرب تقسيم نفس الفيديو، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (بوضع غير متصل بالكامل):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/pose_angles_and_actions.py --out /tmp/sdc_t06_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_pose_action_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Cao et al. — OpenPose: Realtime Multi-Person 2D Pose Estimation](https://arxiv.org/abs/1812.08008) — الورقة المرجعية لخرائط الحرارة وربط المفاصل البشرية في الزمن الحقيقي.
- [Sun et al. — Deep High-Resolution Representation Learning for Human Pose Estimation (`HRNet`)](https://arxiv.org/abs/1902.09212) — الحفاظ على التمثيل المكاني عالي الدقة لإنتاج خرائط حرارية غاوسية دقيقة للمفاصل.
- [Tran et al. — A Closer Look at Spatiotemporal Convolutions for Action Recognition (`R(2+1)D`)](https://arxiv.org/abs/1711.11248) — تفكيك الالتفاف ثلاثي الأبعاد إلى التفاف مكاني `2D` وزمني `1D` لتحسين الدقة وكفاءة التدريب.
- [COCO Dataset — Official Keypoint Evaluation (`OKS` Specification)](https://cocodataset.org/#keypoints-eval) — التعريف القياسي المعتمد لمعادلة `Object Keypoint Similarity` ومعاملات $\kappa_i$.
- [OpenCV 4.x Official Tutorials (GitHub) — Optical Flow (`Lucas-Kanade` & `Farneback`)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_video/py_lucas_kanade/py_lucas_kanade.markdown) — الدليل التطبيقي الرسمي لمعادلة التدفق البصري وتنفيذ `calcOpticalFlowPyrLK` و`calcOpticalFlowFarneback`.
- [Google AI Edge — MediaPipe Pose Landmarker Guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) — الدليل العملي لتقدير مفاصل الجسم الفوري على الأجهزة الطرفية.

### شروحات فيديو مختارة (YouTube)
- [First Principles of Computer Vision — Lucas-Kanade Method | Optical Flow](https://www.youtube.com/watch?v=6wMoHgpVUn8) *(EN — اشتقاق رياضي صافٍ لمعادلة ثبات السطوع ومصفوفة التدرجات في Lucas-Kanade)*.
- [AI Platform Engineering — Keypoint Detection & Pose Estimation](https://www.youtube.com/watch?v=tss25KAfURY) *(EN — شرح مرئي لتدريب خرائط الحرارة الغاوسية ومقاييس PCK وOKS)*.
- [Ultralytics — How to Do Pose Estimation with YOLO and MediaPipe](https://www.youtube.com/watch?v=EoNV0JDCJA8) *(EN — مقارنة تطبيقية لخطوط تقدير الوضعية في الفيديو الفوري)*.

---

[المحطة السابقة: محولات الرؤية (ViT)](../11-vision-transformers/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md)
