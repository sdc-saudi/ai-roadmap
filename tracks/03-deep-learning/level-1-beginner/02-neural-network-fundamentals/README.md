[⬅️ المحطة السابقة](../01-tensors-and-autodiff/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-losses-and-optimizers/README.md)

---

# المحطة 02 — `Neural network fundamentals` | أساسيات الشبكات العصبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/02-neural-network-fundamentals/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — الموترات والتفاضل التلقائي](../01-tensors-and-autodiff/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mlp_forward_activations.py`](examples/mlp_forward_activations.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تتكون الشبكة العصبية متعددة الطبقات (`MLP`) من تكديس **تحويلات خطية (`Linear Layers`)** تتخللها **دوال تفعيل غير خطية (`Activation Functions`)**.  
بدون دوال التفعيل مثل `ReLU` أو `GELU`، ينهار أي عدد من الطبقات الخطية إلى تحويل خطي واحد عاجز عن حل مسائل غير قابلة للفصل خطياً مثل بوابة `XOR`! كما تحدد **تهيئة الأوزان (`He / Xavier Initialization`)** بقاء التباين مستقراً عبر الطبقات عند بدء التدريب.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم التحويل الخطي `Wx + b` وحساب عدد المعاملات القابلة للتدريب بدقة لكل طبقة.
2. المقارنة العملية بين دوال التفعيل: `ReLU` و`Sigmoid` و`Tanh` و`GELU` و`Softmax`.
3. تطبيق تهيئة `He` مع دالة `ReLU`، وتهيئة `Xavier` مع دالتَي `Tanh` و`Sigmoid` لتفادي تلاشي التفعيل.
4. توضيح كيف تصنع الطبقات المخفية غير الخطية حدود قرار تعالج مسألة `XOR` غير الخطية.

---

## 3. الشرح المفاهيمي والتقني المركز

### تدفق البيانات داخل شبكة عصبية متعددة الطبقات (2-Layer MLP)

```mermaid
flowchart LR
    X["Input Vector x"] --> L1["Linear Layer 1<br/>z1 = W1*x + b1 (He Init)"]
    L1 --> A1["Non-Linearity<br/>ReLU / GELU"]
    A1 --> L2["Linear Layer 2<br/>logits = W2*h + b2"]
    L2 --> SM["Softmax<br/>Class Probabilities"]
```

- **لماذا تفشل التهيئة الصفرية؟** إذا بدأت جميع الأوزان بالقيمة `0` فستحصل جميع العصبونات في الطبقة المخفية على التدرج نفسه وتظل متطابقة للأبد (**Symmetry Breaking Failure**).
- **الاختيار القياسي لدوال التفعيل:** تُستخدم `ReLU` أو `GELU` للطبقات المخفية لتفادي تشبّع التدرجات، بينما تُخصص `Softmax` أو `Sigmoid` لطبقة الإخراج الاحتمالية.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تهيئة جميع الأوزان بالأصفار أو بقيم متساوية | تعطل كسر التناظر فتتعلم جميع العصبونات الميزة نفسها | التهيئة العشوائية المضبوطة التباين عبر `He` أو `Xavier` |
| استخدام `Softmax` مع طبقة تخرج `logits` ممررة لدالة خسارة تتوقع `logits` خام | تطبيق `Softmax` مرتين يشوّه التدرجات ويبطئ التدريب | ترك طبقة الإخراج بصيغة قيم خام (`logits`) وتطبيق `Softmax` عند الاستدلال أو حساب الاحتمال فقط |
| إغفال دوال التفعيل بين الطبقات المتتالية | انهيار الشبكة العميقة رياضياً إلى انحدار خطي واحد | إدراج تفعيل غير خطي بعد كل طبقة خطية ما عدا طبقة الإخراج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Tutorials — Build the Neural Network](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) — شرح عملي لبناء الوحدات والطبقات الخطية ودوال التفعيل في `PyTorch`.
- [Stanford CS231n — Neural Networks Part 1](https://cs231n.github.io/neural-networks-1/) — تحليل رياضي وهندسي لدوال التفعيل وتهيئة الأوزان ومشكلة تشبع التدرج.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Neural Networks & Transformers Series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) *(EN)* — *السلسلة البصرية الكاملة لفهم الشبكات العصبية.*
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN)* — *بناء الطبقات الخطية ودوال التفعيل باستخدام PyTorch.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن المثال قيماً عددية لدوال التفعيل (`ReLU`، `Sigmoid`، `GELU`)، ويحسب معاملات شبكة `MLP` ثنائية الطبقات وخرجها الاحتمالي، كما ينفّذ حلاً هندسياً غير خطي لمسألة `XOR` عبر عصبونين من نوع `ReLU`، بينما يختبر الدفتر استقرار التباين عبر `6` طبقات.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/mlp_forward_activations.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — أساسيات الشبكات العصبية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب عدد المعاملات في طبقة خطية `(in_features * out_features + out_features)`.
- [ ] التمييز بين `He Init` و`Xavier Init` وأثر كل منهما على تباين المخرجات عبر العمق.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/mlp_forward_activations.py`](examples/mlp_forward_activations.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-tensors-and-autodiff/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-losses-and-optimizers/README.md)
