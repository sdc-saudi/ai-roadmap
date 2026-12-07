[⬅️ المحطة السابقة](../09-ocr-and-document-vision/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-vision-transformers/README.md)

---

# المحطة 10 — `Transfer learning for vision` | نقل التعلّم في الرؤية الحاسوبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/10-transfer-learning-for-vision/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_transfer_learning.py`](examples/vision_transfer_learning.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في معظم المشاريع الواقعية (كفحص عيوب التصنيع أو الصور الطبية) لا تتوفر ملايين الصور المصنفة بل بضع عشرات أو مئات فقط!  
يحل **نقل التعلّم (`Transfer Learning`)** هذه العقبة بإعادة استخدام مرشحات العمود الفقري المدرّبة مسبقاً (`Pretrained Backbone`) على مجموعات ضخمة (مثل كاشفات الحواف والنسيج)، ثم الاكتفاء بتدريب رأس تصنيف خفيف أو **فك التجميد التدريجي (`Progressive Unfreezing`)** بمعدل تعلّم أصغر بمقدار `10×` للحفاظ على التمثيلات المكتسبة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. مقارنة ثلاث استراتيجيات على بيانات صغيرة (`5` صور لكل فئة فقط): **التدريب من الصفر**، **المستخلص المجمّد (`Frozen Feature Extractor`)**، و**فك التجميد التدريجي**.
2. حساب عدد المعاملات القابلة للتدريب (`Trainable Parameters`) في كل وضع وتأثيره في تقليل التكيّف المفرط (`Overfitting`).
3. تطبيق **معدلات التعلّم التفاضلية (`Discriminative Learning Rates`)** بين رأس التصنيف والعمود الفقري.
4. إثبات التفوق التجريبي لنقل التعلّم على التدريب العشوائي في البيئات محدودة البيانات.

---

## 3. الشرح المفاهيمي والتقني المركز

### مقارنة استراتيجيات نقل التعلّم في الرؤية

```mermaid
flowchart LR
    IMG["Small Target Dataset<br/>(5 images / class)"] --> BB["Pretrained Edge/Blob Backbone"]
    BB --> M1["Mode A: Random Scratch<br/>(High Overfitting Risk)"]
    BB --> M2["Mode B: Frozen Backbone<br/>(Train Softmax Head Only)"]
    BB --> M3["Mode C: Progressive Unfreeze<br/>(Stage 1 Head -> Stage 2 0.1x Backbone LR)"]
```

- **لماذا يتفوق العمود الفقري المجمّد على التدريب من الصفر عند صغر البيانات؟** لأن الحواف الأفقية والرأسية والبقع هي سمات بصرية عامة تشترك فيها معظم الصور؛ إعادة توظيفها جاهزة تحمي النموذج من حفظ الضوضاء العشوائية في العشرين صورة.
- **لماذا نفك التجميد بمعدل تعلّم أصغر؟** لتكييف السمات برفق مع المجال الجديد دون تدمير الأوزان المسبقة بتحديث عنيف في الحقبة الأولى (`Catastrophic Forgetting`).

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فك تجميد الشبكة كاملة من الحقبة الأولى مع رأس عشوائي بمعدل تعلّم كبير | تدرجات الرأس العشوائي تدمر أوزان العمود الفقري المدرّبة مسبقاً | تدريب الرأس وحده أولاً ثم فك التجميد التدريجي بمعدل تعلّم `0.1x LR` |
| نسيان مطابقة التطبيع (`Mean/Std`) المستخدم أثناء التدريب المسبق للعمود الفقري | إرسال توزيع أرقام مختلف تماماً عن المتوقع وتدهور السمات المستخرجة | استخدام نفس إحصائيات التطبيع القياسية الخاصة بالنموذج المسبق |
| إعادة تدريب كافة الطبقات على `30` صورة دون تكثير بيانات | حفظ تام لصور التدريب وانهيار التعميم | الإبقاء على العمود الفقري مجمّداً أو فك الكتلة الأخيرة فقط مع تكثير البيانات |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — النهج العملي لفك التجميد التدريجي ومعدلات التعلّم التفاضلية في الرؤية.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — المبادئ النظرية لنقل التعلّم ومتى نجمد أو نعيد الضبط.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — ضبط `requires_grad` ومجموعات معاملات المحسّن في `PyTorch`.

### ب) مصادر إضافية مختارة
- [PyTorch Tutorials — Transfer Learning for Computer Vision](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — الدليل الرسمي لتجميد وضبط النماذج البصرية المدرّبة مسبقاً.
- [Yosinski et al. — How Transferable Are Features in Deep Neural Networks?](https://arxiv.org/abs/1411.1792) — الدراسة الكلاسيكية لقابلية انتقال السمات عبر طبقات الشبكات البصرية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Deep Learning for Computer Vision Course](https://www.youtube.com/watch?v=IA3WxTTPXqQ) *(EN)* — *إعادة توظيف الشبكات المدربة مسبقاً لمهام الرؤية الخاصة.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *استراتيجيات الضبط الدقيق للمستخلصات البصرية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينشئ التطبيق بيانات فحص أسطح صناعية صغيرة جداً (`15` صورة تدريب فقط لثلاث فئات: `clean`، `crack`، `spot`) ويقارن أداء ودقة التحقق وعدد المعاملات المدربة بين التدريب من الصفر، والعمود الفقري المجمّد، وفك التجميد التدريجي بمعدل تعلّم تفاضلي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vision_transfer_learning.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — نقل التعلّم في الرؤية الحاسوبية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب تدريب رأس التصنيف أولاً قبل فك تجميد طبقات التكييف.
- [ ] التمييز بين عدد المعاملات القابلة للتدريب وتأثيره في تجنّب الحفظ المفرط.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vision_transfer_learning.py`](examples/vision_transfer_learning.py) وإتمام [`assignment.md`](assignment.md).
- [ ] إكمال [مشروع المستوى المتوسط](../project-object-detection-tracking-prototype/README.md) قبل الانتقال إلى المستوى المتقدم.

---

[⬅️ المحطة السابقة](../09-ocr-and-document-vision/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-vision-transformers/README.md)
