[⬅️ المحطة السابقة](../04-backpropagation-implementation/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-regularization-and-normalization/README.md)

---

# المحطة 05 — `Training loops` | حلقات التدريب في PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/05-training-loops/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pytorch_style_training_loop.py`](examples/pytorch_style_training_loop.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تُعد **حلقة التدريب (`Training Loop`)** العمود الفقري الذي يجمع البيانات والمعمارية ودالة الخسارة والمحسّن في مسار تشغيلي منضبط.  
يتطلب بناء حلقة تدريب موثوقة في `PyTorch` إدارة خلط الدفعات المصغرة (`Mini-Batch Shuffling`)، جدولة معدل التعلّم (`Cosine Annealing with Warmup`)، قص التدرجات (`Gradient Clipping`) لمنع الانهيار، والتبديل الصارم إلى وضع التقييم مع **التوقف المبكر (`Early Stopping`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تجهيز تقسيم بيانات منضبط (`Train / Validation`) مع خلط عشوائي بذرة ثابتة لكل حقبة (`Epoch`).
2. تطبيق جدولة معدل التعلّم `Cosine Warmup + Decay` لتحقيق انطلاقة هادئة واستقرار نهائي.
3. حماية التحديثات عبر قص معيار التدرج العالمي (`Global L2 Gradient Clipping`).
4. فصل مرحلة التقييم بوضوح وتفعيل التوقف المبكر لحفظ أفضل نقطة فحص (`Best Checkpoint`).

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة حياة حلقة التدريب والانتقال بين التدريب والتقييم

```mermaid
flowchart TD
    EP["Start Epoch + Shuffle Train Data"] --> MB["Mini-Batch Forward Pass"]
    MB --> LOSS["Compute Loss + Backward"]
    LOSS --> CLIP["Clip Global Grad Norm (<= max_norm)"]
    CLIP --> STEP["Optimizer Step + Cosine LR Update"]
    STEP --> VAL["Eval Mode on Validation Split"]
    VAL --> ES{"Val Loss Improved?"}
    ES -- "Yes" --> SAVE["Reset Patience + Save Best"]
    ES -- "No" --> PAT{"Patience Exhausted?"}
    PAT -- "Yes" --> STOP["Trigger Early Stopping"]
    PAT -- "No" --> EP
```

- **دور الإحماء التدريجي (`LR Warmup`):** البدء بمعدل تعلّم صغير خلال الخطوات الأولى يمنع الأوزان العشوائية الأولية من القفز بعنف قبل استقرار إحصائيات التدرج.
- **توازن الدفعة المصغرة (`Mini-Batch`):** الدفعات الصغيرة تضيف ضوضاء مفيدة للتعميم وتستهلك ذاكرة أقل، بينما تحافظ الدفعات الأكبر على استغلال معالجات الرسوميات (`GPU`).

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نسيان تفعيل `model.eval()` و`torch.no_grad()` أثناء التحقق | تحديث خاطئ لإحصائيات التطبيع أو إبقاء Dropout مفعلاً مع استهلاك ذاكرة الرسم البياني | عزل التقييم في دالة مستقلة لا تحسب التدرجات ولا تعدل حالة التدريب |
| إجراء التوقف المبكر بناءً على خسارة التدريب بدلاً من خسارة التحقق | تستمر الشبكة في حفظ الضوضاء (`Overfitting`) لأن خسارة التدريب تواصل الهبوط | ربط التوقف المبكر وحفظ أفضل نموذج بمقاييس مجموعة التحقق (`Validation`) فقط |
| تحديث جدولة معدل التعلّم مرة كل حقبة عندما يكون محسوباً بالخطوات | تشوّه مسار الانخفاض أو بقاء معدل التعلّم مرتفعاً لنهاية التدريب | مواءمة `total_steps` بدقة مع عدد خطوات الدفعات الفعلي |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Tutorials — Optimizing Model Parameters](https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) — المرجع الرسمي لكتابة حلقة التدريب والاختبار القياسية في `PyTorch`.
- [PyTorch Tutorials — Datasets & DataLoaders](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html) — آلية تجهيز الدفعات والخلط والتحميل الموازي للبيانات.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN)* — *كتابة حلقة التدريب الكاملة مع الدفعات وجدولة معدل التعلّم.*
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN)* — *متابعة الخسارة وتحديث الأوزان في كل دورة تدريب.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي السكربت دورة تدريب كاملة على بيانات غير خطية من 3 فئات تشمل تقطيع الدفعات، إحماء وتخفيض `Cosine LR`، قص التدرج العالمي `max_norm=2.0`، ومراقبة التوقف المبكر.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/pytorch_style_training_loop.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حلقات التدريب في PyTorch (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم تسلسل `forward -> loss -> backward -> clip -> step -> eval` داخل حلقة التدريب.
- [ ] ضبط معامل `patience` ومتابعة الفرق بين `train_loss` و`val_loss`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/pytorch_style_training_loop.py`](examples/pytorch_style_training_loop.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لتتويج المستوى عبر [مشروع المستوى المبتدئ](../project-train-compare-basic-neural-nets/README.md).

---

[⬅️ المحطة السابقة](../04-backpropagation-implementation/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-regularization-and-normalization/README.md)
