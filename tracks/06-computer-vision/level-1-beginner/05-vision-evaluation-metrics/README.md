[⬅️ المحطة السابقة](../04-image-classification-basics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-object-detection/README.md)

---

# المحطة 05 — `Vision evaluation metrics` | مقاييس التقييم في الرؤية الحاسوبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/05-vision-evaluation-metrics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — أساسيات تصنيف الصور](../04-image-classification-basics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_metrics_suite.py`](examples/vision_metrics_suite.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الدقة البسيطة (`Accuracy`) قد تبدو مطمئنة (`95%`) بينما يفشل النظام تماماً على فئة نادرة أو يضع الصندوق المحيط في موقع خاطئ!  
تختلف مقاييس الرؤية الحاسوبية جذرياً باختلاف المهمة: فالتصنيف يحتاج **`Top-K Accuracy`** و**`Macro-F1`**، وكشف الأجسام يقاس بمقياس **`IoU`** و**`AP / mAP`** عبر منحنى الدقة والاسترجاع، بينما تعتمد التجزئة على **`Dice Coefficient`** و**`mIoU`**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب مقاييس التصنيف **`Top-1 / Top-K`** ومصفوفة الالتباس (**`Confusion Matrix`**) و**`Macro-F1`**.
2. تطبيق تقاطع على اتحاد الصناديق (**`Bounding Box IoU`**) وفهم عتبات المطابقة في الكشف.
3. بناء حاسب **`Average Precision (AP@0.5)`** ومتوسط **`mAP`** المرتب حسب درجة الثقة.
4. قياس جودة التجزئة الثنائية عبر معامل **`Dice`** (`2|A∩B| / (|A|+|B|)`).

---

## 3. الشرح المفاهيمي والتقني المركز

### خريطة مقاييس الرؤية حسب المهمة

```mermaid
flowchart TD
    TASK["Vision Task"] --> CLS["Classification<br/>Top-1 / Top-K + Macro-F1"]
    TASK --> DET["Object Detection<br/>Box IoU + Ranked AP@0.5 / mAP"]
    TASK --> SEG["Segmentation<br/>Pixel Dice & mIoU"]
```

- **لماذا يتفوق `AP` على `Accuracy` في الكشف؟** لأن عدد الصناديق الخلفية السالبة (`True Negatives`) غير محدود عملياً؛ لذا يرتب `AP` التنبؤات من أعلى ثقة إلى أدناها ويحسب المساحة تحت منحنى `Precision-Recall`.
- **حساسية `Dice` مقابل `Pixel Accuracy`:** إذا كان الورم يغطي `2%` من صورة الأشعة فقط، فنموذج يتنبأ بالخلفية دائماً يحقق `98%` دقة بكسلات لكن **`Dice = 0.0`**.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التقييم | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء بدقة البكسلات (`Pixel Accuracy`) في صور غير متوازنة | تضخّم كاذب للأداء بينما التجزئة مفقودة تماماً | الاعتماد على **`Dice`** و**`mIoU`** للفئات المستهدفة |
| السماح لأكثر من تنبؤ بمطابقة نفس الصندوق الأرضي (`GT Box`) | احتساب تكرارات كاذبة بوصفها `True Positives` ورفع `AP` خطأً | تعليم كل صندوق أرضي كمطابق مرة واحدة فقط لأعلى ثقة أولاً |
| استخدام `Accuracy` وحدها في تصنيف الفئات النادرة | تجاهل انهيار الفئة الأقلية رغم نجاح الفئات الكبرى | رصد **`Macro-F1`** ومصفوفة الالتباس لكل فئة على حدة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — تحليل مصفوفات الالتباس وتقييم نماذج التصنيف البصري.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — فهم `IoU` و`Precision/Recall` في كشف الأجسام.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التحقق المنهجي من مقاييس النماذج وتقييم التعميم.

### ب) مصادر إضافية مختارة
- [COCO Detection Evaluation Metrics](https://cocodataset.org/#detection-eval) — المرجع القياسي لحساب `AP@0.5` و`mAP@[0.50:0.95]`.
- [TorchMetrics — Classification & Detection Metrics](https://lightning.ai/docs/torchmetrics/stable/) — التوثيق المرجعي لمقاييس الرؤية الحديثة.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — *قراءة مصفوفة الارتباك وتقييم دقة المصنّفات البصرية.*
- [StatQuest — ROC and AUC, Clearly Explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(EN)* — *تفسير منحنيات الثقة والمفاضلة بين الاسترجاع والدقة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يجمع التطبيق حزمة تقييم موحدة تحسب `Top-1 / Top-2`، مصفوفة الالتباس، `Macro-F1`، تقاطع `IoU`، `AP@0.5` لفئتين (`car` و`person`)، و`Dice` على قناع ثنائي بدقة عالية وبلا مكتبات خارجية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vision_metrics_suite.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقاييس التقييم في الرؤية الحاسوبية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين `Macro-F1` و`Top-K Accuracy` في مهام التصنيف متعددة الفئات.
- [ ] تتبع آلية مطابقة الصناديق المرتبطة بدرجة الثقة داخل حساب `AP@0.5`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vision_metrics_suite.py`](examples/vision_metrics_suite.py) وإتمام [`assignment.md`](assignment.md).
- [ ] تتويج المستوى عبر [مشروع المستوى المبتدئ](../project-image-classifier-and-evaluation/README.md) قبل متابعة المستوى المتوسط.

---

[⬅️ المحطة السابقة](../04-image-classification-basics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-object-detection/README.md)
