[⬅️ المحطة السابقة](../03-feature-extraction-and-augmentation/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-vision-evaluation-metrics/README.md)

---

# المحطة 04 — `Image classification basics` | أساسيات تصنيف الصور

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/04-image-classification-basics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/shape_classifier_basics.py`](examples/shape_classifier_basics.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

**تصنيف الصور (`Image Classification`)** هو المهمة الجوهرية الأولى في الرؤية الحاسوبية: تحويل شبكة بكسلات صماء إلى احتمال دلالي لكل فئة (`circle`، `square`، `triangle`).  
فهم دورة التصنيف كاملة — من تطبيع البكسلات واستخلاص السمات المكانية والشكلية إلى دالة **`Softmax`** وخسارة **`Cross-Entropy`** والتنظيم (`L2 Weight Decay`) — يبني القاعدة الصافية قبل الدخول إلى الشبكات الالتفافية العميقة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. توليد بيانات صور تركيبية متعددة الفئات مع تغييرات واقعية في الإزاحة والحجم والضوضاء.
2. تحويل مصفوفة الصورة `16×16` إلى متجه ميزات مُطبّع يجمع بين **التوزيع المكاني (`4×4 Grid Pooling`)** والمؤشرات الهندسية.
3. تدريب مصنّف **`Softmax`** متعدد الفئات عبر خوارزمية النزول التدرجي مع خسارة **`Cross-Entropy`** وتنظيم **`L2`**.
4. تقييم فجوة التعميم بين دقتي التدريب والتحقق (`Train vs Val`) ورصد احتمالات الفئات.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط تصنيف الصور الأساسي

```mermaid
flowchart LR
    IMG["16x16 Grayscale Image"] --> FE["Spatial 4x4 Grid + Shape Cues<br/>20-Dim Feature Vector"]
    FE --> LIN["Linear Logits<br/>W · x + b"]
    LIN --> SM["Softmax Probabilities<br/>Sum = 1.0"]
    SM --> CE["Cross-Entropy Loss + L2<br/>Gradient Update"]
```

- **دور `Softmax` و`Log-Sum-Exp`:** يحول دالة `Softmax` النتائج الخام (`Logits`) إلى توزيع احتمالي، ويمنع طرح `max(logits)` قبل حساب الدالة الأسية من حدوث طفح عددي (`Numerical Overflow`).
- **متى تبرز قوة الميزات الهندسية؟** في المشكلات ذات البيانات الصغيرة، توفر الميزات البنيوية (نسبة الامتلاء والتماثل الرأسي) إشارة تفصل المثلث عن المربع حتى بعدد عينات محدود.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والتحقق | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير قيم بكسلات خام `[0, 255]` دون تطبيع إلى المصنف | تذبذب التدرجات وتشبع `Softmax` عند القيم القصوى | قسمة الشدة على `255.0` أو التقييس المعياري (`Standardization`) |
| تقييم المصنف على نفس عينات التدريب فقط | إخفاء مشكلة الحفظ الأعمى (`Overfitting`) عند تغير المواضع | فصل مجموعة تحقق مستقلة ببذرة وتوليد منفصلين |
| حساب `exp(logit)` مباشرة دون طرح أكبر قيمة | خطأ `OverflowError` أو ظهور قيم `NaN` أثناء التدريب | استخدام الصيغة المستقرة: `exp(z_i - max(z))` دائماً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — بناء أول مصنّف صور عملي وتفسير مصفوفات التنبؤ والاحتمالات.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — أساسيات `Softmax` وخسارة `Cross-Entropy` والتنظيم.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — هيكلة دفعات التدريب وكتابة حلقة تدريب المصنف.

### ب) مصادر إضافية مختارة
- [Stanford CS231n — Image Classification Pipeline](https://cs231n.github.io/classification/) — الشرح الكلاسيكي لتصنيف الصور والمصنفات الخطية ودالة `Softmax`.
- [PyTorch Tutorials — Training a Classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) — التطبيق الرسمي لتدريب مصنف صور متعدد الفئات واختباره.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Image Classification with CNNs](https://www.youtube.com/watch?v=HGwBXDKFk9I) *(EN)* — *فهم خطوات تصنيف الصور عبر الشبكات الالتفافية.*
- [freeCodeCamp.org — Deep Learning for Computer Vision Course](https://www.youtube.com/watch?v=IA3WxTTPXqQ) *(EN)* — *بناء وتدريب مصنّف صور عملي خطوة بخطوة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني التطبيق `120` صورة تدريبية و`45` صورة تحقق لثلاثة أشكال هندسية (`circle`، `square`، `triangle`)، ثم يستخرج `20` ميزة لكل صورة ويدرّب مصنّف `Softmax` لمدة `80` حقبة حتى تنخفض الخسارة وتصل دقة التحقق لأعلى من `85%`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/shape_classifier_basics.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — أساسيات تصنيف الصور (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين الدرجات الخام (`Logits`) وتوزيع `Softmax` وخسارة `Cross-Entropy`.
- [ ] إدراك أهمية الاستقرار العددي بطرح `max(logits)` في حساب الأس.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/shape_classifier_basics.py`](examples/shape_classifier_basics.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-feature-extraction-and-augmentation/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-vision-evaluation-metrics/README.md)
