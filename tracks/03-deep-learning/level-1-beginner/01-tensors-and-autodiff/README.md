[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-neural-network-fundamentals/README.md)

---

# المحطة 01 — `Tensors and autodiff` | الموترات والتفاضل التلقائي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01-tensors-and-autodiff/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + ML concepts` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tensor_autodiff_engine.py`](examples/tensor_autodiff_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تُعد **الموترات (`Tensors`)** ومحرّك **التفاضل التلقائي (`Autograd`)** القلب النابض لأي إطار تعلّم عميق مثل `PyTorch`.  
بدلاً من اشتقاق المعادلات يدوياً لكل معمارية جديدة، يبني المحرك رسماً بيانياً ديناميكياً للعمليات الحسابية أثناء التمرير الأمامي (`Forward Pass`)، ثم يطبّق قاعدة السلسلة عكسياً عبر الترتيب الطوبولوجي (`Topological Sort`) لحساب تدرج كل وزن تلقائياً مع مراعاة قواعد الأبعاد والبث (`Broadcasting`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم تمثيل الموتر في الذاكرة (`Shape`، `Dtype`، `Strides`) وقواعد بث الأبعاد (`Broadcasting`).
2. بناء عقدة تفاضل تلقائي ديناميكية (`Value`) تحفظ الآباء والعمليات وتطبّق الترتيب الطوبولوجي.
3. تنفيذ `backward()` لحساب المشتقات الجزئية بدقة والتحقق منها أمام المشتقات العددية.
4. إدراك خطورة تراكم التدرجات (`Gradient Accumulation`) وضرورة استدعاء `zero_grad()` قبل كل خطوة تحديث.

---

## 3. الشرح المفاهيمي والتقني المركز

### آلية التمرير الأمامي وبناء الرسم البياني ثم التفاضل العكسي

```mermaid
flowchart LR
    X["Inputs & Weights (x, w, b)"] --> F["Forward Pass<br/>بناء الرسم البياني (DAG)"]
    F --> L["Scalar Loss (L)"]
    L --> T["Topological Sort<br/>ترتيب عكسي للعقد"]
    T --> B["Chain Rule backward()<br/>حساب التدرجات (grad)"]
    B --> Z["zero_grad() before next step<br/>تصفير التراكم"]
```

- **تراكم التدرجات الافتراضي:** يجمع `PyTorch` التدرجات (`+=`) عبر الاستدعاءات المتتالية؛ وهي ميزة مفيدة لتراكم الدفعات (`Gradient Accumulation`) لكنها تسبب انحراف التدريب إن أُهمل تصفيرها.
- **الرسوم البيانية الديناميكية (`Define-by-Run`):** يُنشأ الرسم البياني في كل تمرير أمامي مما يتيح استخدام جمل الشرط والحلقات البرمجية في بايثون بحرية تامة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نسيان تصفير التدرجات (`zero_grad()`) بين الخطوات | تتجمع تدرجات الدفعات القديمة مع الجديدة فينفجر التحديث أو ينحرف المسار | تصفير `grad = 0.0` في بداية كل خطوة تحديث قبل `backward()` |
| عدم تطابق أبعاد الموترات في الضرب المصفوفي أو البث | توقف التنفيذ فوراً أو بث خاطئ يدمّر الحسابات بصمت | التحقق الصريح من `shape` عبر `assert` عند حدود الطبقات |
| استدعاء `backward()` على موتر غير قياسي بدون تحديد `grad_output` | يرفض `Autograd` الاشتقاق لأن قاعدة السلسلة تبدأ من دالة خسارة قياسية (`Scalar`) | اختزال الخسارة عبر `mean()` أو `sum()` قبل استدعاء `backward()` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Documentation — Autograd Mechanics](https://pytorch.org/docs/stable/autograd.html) — المرجع الرسمي لآلية حفظ الرسم البياني والحسابات الخلفية في `PyTorch`.
- [Andrej Karpathy — micrograd](https://github.com/karpathy/micrograd) — أبسط تطبيق عملي لبناء محرك تفاضل تلقائي ديناميكي من الصفر.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN)* — *بناء محرك التفاضل التلقائي من الصفر لفهم رسم العمليات الحسابية.*
- [3Blue1Brown — But What Is a Neural Network? (Ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) *(EN)* — *الحدس البصري لطبقات الشبكة العصبية وتمثيل البيانات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك تفاضل تلقائي متكامل (`Value`) مع الترتيب الطوبولوجي، ويقارن المشتقات التحليلية بالمشتقات العددية، كما يوضح عملياً أثر نسيان `zero_grad()` ويطبّق ضرب المصفوفات وبث متجه الانحياز عبر `MiniTensor`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/tensor_autodiff_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — الموترات والتفاضل التلقائي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين التمرير الأمامي لبناء الرسم البياني والتمرير الخلفي لتطبيق قاعدة السلسلة.
- [ ] فهم سبب ضرورة `zero_grad()` والتمييز بينه وبين التراكم المقصود للدفعات.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/tensor_autodiff_engine.py`](examples/tensor_autodiff_engine.py) وإتمام [`assignment.md`](assignment.md).

---

[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-neural-network-fundamentals/README.md)
