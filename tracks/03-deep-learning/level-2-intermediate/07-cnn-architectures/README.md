[⬅️ المحطة السابقة](../06-regularization-and-normalization/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-sequence-models/README.md)

---

# المحطة 07 — `CNN architectures` | معماريات الشبكات الالتفافية (CNNs)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/07-cnn-architectures/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — التنظيم والتطبيع](../06-regularization-and-normalization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cnn_and_resnet_blocks.py`](examples/cnn_and_resnet_blocks.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تستثمر **الشبكات الالتفافية (`Convolutional Neural Networks`)** البنية المكانية للصور والإشارات عبر مرشحات محلية مشتركة الأوزان (`Weight Sharing`)، مما يقلص عدد المعاملات مقارنة بالطبقات الكثيفة ويمنحها **ثباتاً للإزاحة (`Translation Equivariance`)**.  
مع تعمق الشبكات، أدّت **الوصلات المتبقية (`ResNet Skip Connections`)** إلى كسر حاجز تدهور التدريب عبر فتح طريق سريع لتدفق التدرجات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب أبعاد المخرجات المكانية بدقة من الحجم والمرشح والحشو والخطوة: `floor((H + 2P - K) / S) + 1`.
2. تنفيذ الالتفاف ثنائي الأبعاد (`Conv2D`) والتجميع الأعظمي (`MaxPool2D`) لاستخلاص الحواف والسمات.
3. فهم كيف توسّع الطبقات المتتالية مع التجميع **الحقل الاستقبالي (`Receptive Field`)**.
4. بناء كتلة متبقية (`ResNet Block: ReLU(F(x) + x)`) والتحقق من قدرتها على تمرير الهوية بسلاسة.

---

## 3. الشرح المفاهيمي والتقني المركز

### بنية الكتلة الالتفافية والوصلة المتبقية في ResNet

```mermaid
flowchart LR
    IN["Feature Map x"] --> C1["Conv2D (3x3, pad=1) + ReLU"]
    C1 --> C2["Conv2D (3x3, pad=1)"]
    IN -- "Identity Shortcut (+x)" --> ADD["Elementwise Add"]
    C2 --> ADD
    ADD --> OUT["ReLU Output + MaxPool2D"]
```

- **توفير المعاملات عبر الالتفاف:** معالجة صورة `224×224×3` بطبقة `Linear` واحدة إلى `1024` عصبون يستهلك `154` مليون معامل، بينما يستهلك مرشح `3×3` لعدد `64` قناة أقل من ألفي معامل!
- **قاعدة الوصلة المتبقية (`Shortcut`):** عندما تتغير الأبعاد المكانية أو عدد القنوات بسبب `stride=2`، يجب إسقاط المسار الجانبي عبر التفاف `1×1` ليتطابق مع شكل `F(x)` قبل الجمع.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نسيان مطابقة الأبعاد عند استخدام `stride=2` داخل كتلة `ResNet` | فشل الجمع المباشر `F(x) + x` لاختلاف الارتفاع والعرض أو القنوات | تمرير `x` عبر `1×1 Conv` بالخطوة نفسها (`Projection Shortcut`) |
| إغفال الحشو (`Padding=0`) في الشبكات العميقة متعددة الطبقات | انكماش سريع للصورة وفقدان معلومات الحواف حتى تصل الأبعاد إلى الصفر | استخدام `padding = kernel_size // 2` مع `stride=1` للحفاظ على الحجم المكاني |
| استخدام `MaxPool` مبكراً وبشكل مفرط في المراحل الأولى | ضياع التفاصيل الدقيقة الضرورية لاكتشاف الأجسام الصغيرة أو التجزئة | الاقتصار على تدرج مكاني محسوب عبر خطوة `2` أو استبدالها بطبقة `Global Average Pooling` في النهاية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — مرجع شامل لحساب أبعاد الالتفاف والحقل الاستقبالي والطبقات المجمّعة.
- [He et al. — Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) — الورقة البحثية التي قدمت الوصلات المتبقية وحلت مشكلة تدهور الشبكات فائقة العمق.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — But What Is a Convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) *(EN)* — *الشرح البصري لعملية الالتفاف الرياضي والمرشحات.*
- [StatQuest — Image Classification with CNNs](https://www.youtube.com/watch?v=HGwBXDKFk9I) *(EN)* — *بنية الشبكات الالتفافية وخرائط الميزات والتجميع.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *معمارية الشبكات الالتفافية والكتل المتبقية ResNet.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال خوارزمية `conv2d` كاملة مع الحشو والخطوة على مصفوفة تحتوي حافة عمودية عبر مرشح `Sobel`، ثم يطبّق `MaxPool2D`، ويتحقق عملياً من حفظ الهوية داخل كتلة `residual_block`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/cnn_and_resnet_blocks.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — معماريات الشبكات الالتفافية (CNNs) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التطبيق المباشر لمعادلة حساب الأبعاد الخارجة `(H + 2P - K) // S + 1`.
- [ ] فهم كيف تعالج الوصلة المتبقية تلاشي التدرج وتدهور الأداء مع زيادة العمق.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/cnn_and_resnet_blocks.py`](examples/cnn_and_resnet_blocks.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-regularization-and-normalization/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-sequence-models/README.md)
