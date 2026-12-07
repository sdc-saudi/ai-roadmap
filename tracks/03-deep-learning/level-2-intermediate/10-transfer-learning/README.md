[⬅️ المحطة السابقة](../09-attention-and-transformers/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-generative-architectures/README.md)

---

# المحطة 10 — `Transfer learning` | نقل التعلّم (Transfer Learning)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/10-transfer-learning/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — آلية الانتباه والمحولات](../09-attention-and-transformers/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/transfer_learning_stages.py`](examples/transfer_learning_stages.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تدريب شبكة عميقة من الصفر على مجموعة بيانات صغيرة غالباً ما ينتهي بالتشبع والحفظ السطحي (`Overfitting`) لأن عدد المعاملات يفوق العينات بمرات كثيرة.  
يحوّل **نقل التعلّم (`Transfer Learning`)** المعرفة المستخلصة من ملايين الصور أو النصوص في عمود فقري مدرّب مسبقاً (`Pretrained Backbone`) إلى مهام جديدة خلال دقائق عبر **استخراج الميزات المجمّد (`Feature Extraction`)** أو **الضبط التدريجي بمعدلات تعلّم تفاضلية (`Discriminative LRs`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين استراتيجية التجميد الكامل للعمود الفقري (`Linear Probe`) والضبط الدقيق التدريجي (`Progressive Unfreezing`).
2. تطبيق معدلات تعلّم تفاضلية (أصغر بكثير على الطبقات المبكرة، وأكبر على رأس التصنيف الجديد).
3. حماية المعرفة المسبقة من النسيان الكارثي (`Catastrophic Forgetting`) عند فك التجميد.
4. اختيار الاستراتيجية المثلى بناءً على مصفوفة القرار: حجم البيانات المستهدفة × مدى تشابهها مع بيانات التدريب الأصلية.

---

## 3. الشرح المفاهيمي والتقني المركز

### شجرة القرار الهندسية لاختيار استراتيجية نقل التعلّم

```mermaid
flowchart TD
    DATA["Target Dataset Size & Similarity"] --> SMALL{"Small Data<br/>(< 1,000 samples)?"}
    SMALL -- "Similar Domain" --> FE["Freeze Backbone<br/>Train Classifier Head Only"]
    SMALL -- "Different Domain" --> MID["Freeze Early Layers<br/>Fine-Tune Top Blocks + Head"]
    SMALL -- "Large Data" --> PROG["Stage 1: Head Warmup<br/>Stage 2: Unfreeze All (Discriminative LR)"]
```

- **القاعدة الذهبية للتسلسل الزمني للتدريب:** ابدأ دائماً بتدريب رأس التصنيف الجديد (`Head`) لبضع حقب بينما العمود الفقري مجمّد؛ لأن التدرجات العنيفة من رأس عشوائي غير مهيّأ قد تدمّر مرشحات العمود الفقري إذا فُكّ التجميد فوراً.
- **تجميد إحصائيات `BatchNorm`:** عند الضبط الدقيق ببيانات صغيرة جداً، يُنصح بإبقاء طبقات `BatchNorm` للعمود الفقري في وضع `eval()` كي لا تنهار المتوسطات الجارية المدربة مسبقاً.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام معدل التعلّم الكبير نفسه لرأس التصنيف وللعمود الفقري المدرب مسبقاً | مسح الميزات القوية المكتسبة وحدوث نسيان كارثي خلال الحقبة الأولى | فرض معدل تعلّم أصغر بمقدار `10x` إلى `20x` على العمود الفقري مع إحماء الرأس أولاً |
| إغفال مطابقة التطبيع المسبق (`Mean/Std Normalization`) للبيانات مع النموذج الأصلي | تغذية النموذج بأرقام خارج نطاقه المتوقع فتهبط الدقة بشدة | الالتزام الصارم بخصائص التحضير وتطبيع القناة الخاص بالنموذج المصدري |
| فك تجميد كامل الشبكة مع `100` عينة فقط ومعدل تعلّم مرتفع | انهيار التعميم على بيانات الاختبار | الاكتفاء باستخراج الميزات المجمّد (`Linear Probe`) أو آخر كتلة فقط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Tutorials — Transfer Learning for Computer Vision](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — الدليل العملي الرسمي للمقارنة بين تجميد الطبقات والضبط الدقيق.
- [Stanford CS231n — Transfer Learning Notes](https://cs231n.github.io/transfer-learning/) — جدول المواقف الأربعة لتحديد استراتيجية التجميد حسب الحجم والتشابه.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Deep Learning for Computer Vision Course](https://www.youtube.com/watch?v=IA3WxTTPXqQ) *(EN)* — *تطبيق نقل التعلّم وتجميد الأوزان على بيانات محدودة.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *استراتيجيات التكييف وإعادة تدريب الطبقات العليا.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي السكربت تدريباً على `20` عينة مستهدفة فقط مع `6` ميزات ضوضائية ويقارن ثلاث استراتيجيات: التدريب من الصفر، استخراج الميزات المجمّد (`4` معاملات فقط)، والضبط التدريجي بمعدل تفاضلي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/transfer_learning_stages.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — نقل التعلّم (Transfer Learning) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب تفوق `Linear Probe` على التدريب من الصفر في البيانات الصغيرة.
- [ ] شرح التسلسل الآمن: تدريب الرأس أولاً ثم فك التجميد تدريجياً بمعدل تعلّم صغير.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/transfer_learning_stages.py`](examples/transfer_learning_stages.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لمشروع المستوى عبر [مشروع المستوى المتوسط](../project-transfer-learn-cnn-or-transformer/README.md).

---

[⬅️ المحطة السابقة](../09-attention-and-transformers/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-generative-architectures/README.md)
