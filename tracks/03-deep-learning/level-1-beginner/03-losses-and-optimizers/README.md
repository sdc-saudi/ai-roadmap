[⬅️ المحطة السابقة](../02-neural-network-fundamentals/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-backpropagation-implementation/README.md)

---

# المحطة 03 — `Losses and optimizers` | دوال الخسارة والمحسّنات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/03-losses-and-optimizers/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/losses_and_optimizers.py`](examples/losses_and_optimizers.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تُترجم **دالة الخسارة (`Loss Function`)** جودة تنبؤات النموذج إلى رقم واحد قابل للتقليص، بينما يتولى **المحسّن (`Optimizer`)** توجيه خطوات تحديث الأوزان للنزول إلى قاع الخسارة بكفاءة.  
في الواقع العملي، يؤدي الحساب الساذج لدالة `Cross-Entropy` إلى فيضان عددي (`Overflow`)، كما تتأرجح خوارزمية `SGD` البسيطة في الأودية الضيقة، مما يبرز أهمية حيلة `LogSumExp` ومحسّنات الزخم و`AdamW`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. اختيار دالة الخسارة المناسبة (`MSE` للانحدار، `Cross-Entropy` للتصنيف) وتنفيذ `LogSumExp` للاستقرار العددي.
2. فهم آلية عمل `SGD` و`SGD + Momentum` ودورهما في تهدئة التذبذب وتسريع الحركة في الاتجاهات الثابتة.
3. استيعاب معادلة `AdamW` والفرق الجوهري بين اضمحلال الوزن المفصول (`Decoupled Weight Decay`) وتنظيم `L2` داخل `Adam`.
4. مقارنة سرعة تقارب المحسّنات عملياً على دوال غير محدبة أو متباينة الانحناء (`Rosenbrock / Anisotropic Bowl`).

---

## 3. الشرح المفاهيمي والتقني المركز

### تفاعل دالة الخسارة المستقرة والمحسّن في تحديث الأوزان

```mermaid
flowchart LR
    LOG["Raw Logits"] --> LSE["LogSumExp Trick<br/>طرح القيمة القصوى لمنع Overflow"]
    LSE --> CE["Cross-Entropy Loss"]
    CE --> GR["Gradients (dL/dW)"]
    GR --> OPT{"Optimizer Choice"}
    OPT -- "Momentum" --> M["Velocity Buffer (beta * m + g)"]
    OPT -- "AdamW" --> AW["Adaptive m_hat / sqrt(v_hat)<br/>+ Decoupled Weight Decay"]
    M --> UPD["Updated Weights"]
    AW --> UPD
```

- **الاستقرار العددي عبر حيلة `LogSumExp`:** طرح `max(logits)` لا يغيّر الاحتمالات رياضياً أبداً، لكنه يمنع `math.exp(1000)` من التسبب في انهيار `OverflowError`.
- **لماذا `AdamW` هو المعيار للمحولات؟** في `Adam` التقليدي يتقاسم تنظيم `L2` التحجيم التكيفي `1 / sqrt(v)` فتتلاشى فعاليته، بينما يطبّق `AdamW` الانكماش مباشرة على الأوزان باستقلالية تامة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حساب `log(softmax(logits))` بشكل منفصل على قيم كبيرة أو سالبة جداً | طفح عددي (`inf`) أو أصفار تؤدي إلى `log(0) = NaN` | استخدام صيغة `LogSumExp` الموحدة مباشرة على `logits` |
| اختيار معدل تعلّم `lr` مرتفع جداً مع `AdamW` أو منخفض جداً مع `SGD` | تذبذب وانفجار الخسارة أو توقف التدريب دون تقارب | استخدام قيم معيارية (`1e-3` أو `3e-4` لمحسّن `AdamW`) ومراقبة منحنى الخسارة |
| تطبيق `L2 Penalty` داخل التدرج مع المحسّنات التكيفية | تباين غير متسق في التنظيم عبر المعاملات ذات التدرجات الكبيرة | استخدام `AdamW` بتحجيم وزن مفصول (`Decoupled Weight Decay`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Documentation — torch.optim](https://pytorch.org/docs/stable/optim.html) — الدليل الرسمي لمعاملات `SGD` و`Momentum` و`AdamW` وجدولات التعلّم.
- [Loshchilov & Hutter — Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) — الورقة البحثية التي أوضحت تفوق `AdamW` على `Adam + L2`.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Gradient Descent (Ch. 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) *(EN)* — *كيف تهبط الخوارزمية على سطح دالة الخسارة نحو الحل الأمثل.*
- [StatQuest — Entropy for Data Science](https://www.youtube.com/watch?v=YtebGVx-Fxw) *(EN)* — *فهم دالة الإنتروبيا والخسارة المتقاطعة Cross-Entropy.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يختبر السكربت استقرار دالة `Cross-Entropy` على قيم `logits` ضخمة (`[1000, 1002, 999]`)، ثم يقارن تقارب كل من `SGD` و`Momentum` و`AdamW` على وادي `Rosenbrock` الصعب.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/losses_and_optimizers.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — دوال الخسارة والمحسّنات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تفسير سبب أمان `LogSumExp` أمام الأرقام الكبيرة والسالبة.
- [ ] بيان دور `m_hat` و`v_hat` وتصحيح الانحياز (`Bias Correction`) في خطوات `AdamW` الأولى.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/losses_and_optimizers.py`](examples/losses_and_optimizers.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-neural-network-fundamentals/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-backpropagation-implementation/README.md)
