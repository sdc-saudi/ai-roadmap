[المحطة السابقة: الكشف مفتوح المفردات وتجزئة SAM 2](../07b-open-vocabulary-detection-and-sam2/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md)

---

# المحطة 08 — `Tracking and video pipelines` | التتبع وخطوط معالجة الفيديو

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/08-tracking-and-video-pipelines/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل محلي حتمي بالكامل) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` اشتقاق مرشح كالمان سباعي الأبعاد وخوارزمية هنغاريا ومقاييس `MOTA`/`IDF1`/`HOTA` + `65 د` مختبر فيديو `cv2` متعدد الإطارات مع عائق احتجاب ومقارنة `SORT` ضد `ByteTrack` ثنائي المرحلة + `35 د` تحدي المتعلّم `# TODO` لبناء المرحلة الثانية لإنقاذ المسارات المحتجبة + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 07b — الكشف مفتوح المفردات وتجزئة SAM 2](../07b-open-vocabulary-detection-and-sam2/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/iou_video_tracker.py`](examples/iou_video_tracker.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_video_tracking_checkpoint.py`](tests/test_video_tracking_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تشغيل كاشف الأجسام على كل إطار فيديو بمعزل عن الإطارات السابقة ينتج صناديق بلا ذاكرة زمنية؛ وعند مرور جسم متحرك خلف عمود أو مركبة أخرى تهبط درجة ثقة الكاشف من `0.90` إلى نطاق رمادي (`0.25–0.45`) لعدة إطارات متتالية. المتتبعات الكلاسيكية أحادية العتبة (`SORT`) تقع هنا في معضلة مستحيلة: إذا رفعت عتبة القبول (`>= 0.60`) حُذفت الكشوفات المحتجبة فانقطعت المسارات وحدث **تبدّل معرّفات (`ID Switch`)** فور ظهور الجسم مجدداً؛ وإذا خفضت العتبة (`>= 0.20`) امتلأ المشهد بمسارات كاذبة ناتجة عن ضجيج الخلفية!

تحل هذه المحطة المعضلة هندسياً من الجذور عبر **`cv2`** و**`scipy.optimize.linear_sum_assignment`** و**`torchvision.ops.box_iou`** و**`numpy`** و**`matplotlib`**:
- **توليد وترميز تيار فيديو `RGB` متعدد الإطارات (`24` إطاراً بدقة `96×144` عبر `cv2`):** ثلاثة أهداف متحركة في مسارات متقاطعة تعبر خلف عمود احتجاب أمامي مع ضوضاء قياس وضجيج خلفية منخفض الثقة، وفحص دورة الكتابة والقراءة عبر `cv2.VideoWriter` و`cv2.VideoCapture`.
- **مرشح كالمان الخطي سباعي الأبعاد (`7D Constant-Velocity Box Kalman Filter`):** تمثيل الحالة $\mathbf{x} = [c_x, c_y, s, r, \dot{c}_x, \dot{c}_y, \dot{s}]^\top$ وتحديث مصفوفة التغاير $P$ وكسب كالمان $K$ لتنعيم اهتزاز الكاشف والحفاظ على المسار حتى عند غياب القياس الكامل في ذروة الاحتجاب.
- **ربط `ByteTrack` ثنائي المرحلة بخوارزمية هنغاريا (`linear_sum_assignment`):** المرحلة الأولى تربط المسارات النشطة بالكشوفات عالية الثقة (`>= 0.60`) وتنشئ المسارات الجديدة منها حصراً؛ والمرحلة الثانية تنقذ المسارات غير المطابقة بربطها بالكشوفات منخفضة الثقة (`0.20 <= s < 0.60`) دون تفريخ مسارات ضوضائية، مما يخفض تبدلات الهوية من `3` إلى **`0`** ويرفع **`IDF1` فوق `0.90`** و**`MOTA` فوق `0.85`**!

### مصفوفة القرار الهندسي (أواخر 2026): اختيار معمارية التتبع في الفيديو

| المعمارية | أفضل حالات الاستخدام | زمن الإضافة لكل إطار | المقايضة الهندسية الحاسمة |
| :--- | :--- | :---: | :--- |
| **`ByteTrack` (كالمان + ربط `IoU` ثنائي المرحلة)** | **الافتراضي الأول في الإنتاج (2026)** لكاميرات المرور والمستودعات بمعدل `>= 15 FPS` | **`< 1.5 ms`** (`CPU`) | لا يحتاج شبكة مظهر إضافية؛ ينقذ الأجسام المحتجبة جزئياً بكفاءة فائقة |
| **`BoT-SORT` / `DeepOC-SORT` (تعويض حركة الكاميرا + `Re-ID`)** | كاميرات متحركة (`Drones`/`Dashcams`) أو احتجاب طويل يعقبه تقاطع مسارات متطابقة | `8–25 ms` (`GPU`) | يتطلب نموذج استخلاص بصمة مظهر (`Re-ID`) حساساً لانزياح الإضاءة وزاوية التصوير |
| **متتبعات ذاكرة القناع (`SAM 2 Video Predictor`)** | توسيم الفيديو الدقيق على مستوى البكسل والأجسام المتشكلة غير الصلبة | `45–150 ms` (`GPU`) | دقة حدود ممتازة لكن استهلاك ذاكرة وكمون يمنعان نشره على عشرات الكاميرات الطرفية |

> **متى لا يكفي `ByteTrack` المعتمد على الحركة وحدها؟**
> عندما يكون معدل الإطارات منخفضاً جداً (`< 3 FPS` في أنظمة الأرشفة المتقطعة) أو تتحرك الكاميرا نفسها بعنف مفاجئ دون تعويض حركة (`Camera Motion Compensation`)، تنهار فرضية السرعة الخطية وتداخل `IoU` بين إطارين متتاليين؛ عندئذٍ يجب دمج تعويض التدفق البصري (`CMC`) أو متجهات مظهر `Re-ID` خفيفة (`BoT-SORT`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    KF["توقع كالمان سباعي الأبعاد<br/>x_pred = F x و P_pred = F P F^T + Q"] --> S1["المرحلة 1 في ByteTrack<br/>مطابقة هنغاريا للكشوفات العالية s >= 0.60"]
    DET["كشوفات الإطار t"] --> S1
    S1 -- "مسارات غير مطابقة" --> S2["المرحلة 2 لإنقاذ الاحتجاب<br/>مطابقة هنغاريا للكشوفات المنخفضة 0.20 <= s < 0.60"]
    S1 -- "كشوفات عالية غير مطابقة" --> NEW["إنشاء مسار جديد<br/>فقط من s >= 0.60"]
    S1 -- "مطابقة ناجحة" --> UPD["تحديث كسب كالمان K<br/>وتصفير عداد الغياب"]
    S2 -- "إنقاذ مسار محتجب" --> UPD
```

### 1. مرشح كالمان لصندوق الإحاطة بسرعة ثابتة (`7D Box Kalman Filter`)

نمثّل حالة كل مسار بالمتجه $\mathbf{x}_k = [c_x, c_y, s, r, \dot{c}_x, \dot{c}_y, \dot{s}]^\top \in \mathbb{R}^7$ حيث $s = w \cdot h$ المساحة و$r = w / h$ نسبة العرض إلى الارتفاع، والقياس المرصود $\mathbf{z}_k = [c_x, c_y, s, r]^\top \in \mathbb{R}^4$:

$$\hat{\mathbf{x}}_{k|k-1} = F\,\hat{\mathbf{x}}_{k-1|k-1}, \qquad P_{k|k-1} = F\,P_{k-1|k-1}\,F^\top + Q$$

$$K_k = P_{k|k-1} H^\top \left(H\,P_{k|k-1} H^\top + R\right)^{-1}, \qquad \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + K_k\left(\mathbf{z}_k - H\,\hat{\mathbf{x}}_{k|k-1}\right)$$

### 2. التعيين الثنائي الأمثل ومقاييس التتبع (`MOTA` و`IDF1` و`HOTA`)

بدلاً من المطابقة الجشعة التي تسرق الصندوق المشترك عند تقارب هدفين، نحل مسألة التعيين الخطي الأدنى عبر خوارزمية هنغاريا على مصفوفة الكلفة $C_{ij} = 1 - \text{IoU}(\hat{B}_i, D_j)$، ثم نقيّم جودة التتبع بثلاثة مقاييس متكاملة:

$$\text{MOTA} = 1 - \frac{\sum_t \left(\text{FN}_t + \text{FP}_t + \text{IDSW}_t\right)}{\sum_t \text{GT}_t}, \qquad \text{IDF1} = \frac{2\,\text{IDTP}}{2\,\text{IDTP} + \text{IDFP} + \text{IDFN}}$$

$$\text{HOTA} = \frac{1}{|\mathcal{A}|}\sum_{\alpha \in \{0.05,\dots,0.95\}} \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انفجار تبدّل المعرّفات بعد كل عائق** | ارتفاع `IDSW` وتقطّع مسار المركبة الواحدة إلى عدة أرقام متتالية | حذف الكشوفات متوسطة/منخفضة الثقة قبل التتبع كما في `SORT` أحادي العتبة | تفعيل المرحلة الثانية في `ByteTrack` لربط الكشوفات $\tau_{\text{low}} \le s < \tau_{\text{high}}$ بالمسارات النشطة غير المطابقة |
| **2. طوفان مسارات شبحية في الخلفية** | انهيار `MOTA` بارتفاع `FP` وتفريخ عشرات المعرّفات على ظلال ثابتة | السماح بإنشاء مسارات جديدة من كشوفات المرحلة الثانية منخفضة الثقة | حصر إنشاء المسارات الجديدة (`Track Birth`) في كشوفات المرحلة الأولى $s \ge \tau_{\text{high}}$ مع اشتراط `min_hits >= 2` |
| **3. تبادل الهوية عند تقاطع جسمين متقاربين** | قفز المعرّف `1` إلى الجسم `2` لحظة التقاطع رغم وجود كلا الكشفين | استخدام مطابقة جشعة متسلسلة (`argmax`) بدلاً من التعيين الثنائي الشامل | استخدام `scipy.optimize.linear_sum_assignment` على مصفوفة `1 - box_iou` الكاملة |
| **4. انقلاب المساحة إلى قيمة سالبة أثناء الاحتجاب** | تشوّه أبعاد الصندوق المتوقع أو ظهور `NaN` في `sqrt(s * r)` | استمرار سرعة تقلص المساحة السالبة $\dot{s} < 0$ لعدة إطارات بلا قياس | تصفير $\dot{s}$ تلقائياً داخل `predict()` متى اقتربت $s + \dot{s}$ من الحد الأدنى الموجب |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: شريط إطارات الفيديو المتتبعة قبل الاحتجاب وأثناءه وبعده بثبات المعرّفات، ومنحنى مسار مرشح كالمان سباعي الأبعاد مقابل القياسات الضوضائية والمنخفضة الثقة داخل منطقة العمود الحاجب، ومقارنة مقاييس `MOTA` و`IDF1` و`HOTA` وتبدلات `IDSW` بين `SORT` و`ByteTrack`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/iou_video_tracker.py --out /tmp/sdc_t06_s08.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_video_tracking_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Zhang et al. — ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864) — الورقة المرجعية للربط ثنائي المرحلة واستثمار الكشوفات منخفضة الثقة لمنع انقطاع المسارات.
- [Bewley et al. — Simple Online and Realtime Tracking (`SORT`)](https://arxiv.org/abs/1602.00763) — المرجع الأساسي لدمج مرشح كالمان سباعي الأبعاد مع خوارزمية هنغاريا للتتبع الفوري.
- [Luiten et al. — HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking](https://arxiv.org/abs/2009.07736) — الاشتقاق الرياضي المتوازن لدقة الكشف `DetA` ودقة الربط الهوياتي `AssA`.
- [SciPy Official Docs — `scipy.optimize.linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) — التوثيق الرسمي لحل مسألة التعيين الثنائي الأمثل بخوارزمية هنغاريا.
- [ByteTrack Official Repository (`FoundationVision/ByteTrack`)](https://github.com/FoundationVision/ByteTrack) — الشفرة المرجعية الرسمية لمتتبع `ByteTrack`.

### شروحات فيديو مختارة (YouTube)
- [Umair Code Lab — Multi-Object Tracking from Zero: Kalman Filter to ByteTrack](https://www.youtube.com/watch?v=aIXBtGpYnRs) *(EN — شرح بصري متدرج لمعادلات مرشح كالمان وخوارزمية هنغاريا وانتقالاً إلى ByteTrack)*.
- [Roboflow — Track & Count Objects using YOLOv8 ByteTrack & Supervision](https://www.youtube.com/watch?v=OS5qI9YBkfk) *(EN — تطبيق هندسي لبناء خطوط تتبع وعدّ الكائنات في الفيديو باستخدام ByteTrack)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — مقرر ستانفورد الحديث لتعلم الرؤية العميقة وتحليل الفيديو)*.

---

[المحطة السابقة: الكشف مفتوح المفردات وتجزئة SAM 2](../07b-open-vocabulary-detection-and-sam2/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md)
