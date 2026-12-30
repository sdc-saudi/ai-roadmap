[المحطة السابقة: دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حلقات التدريب في PyTorch](../05-training-loops/README.md)

---

# المحطة 04 — `Backpropagation implementation` | بناء الانتشار العكسي برمجياً

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/04-backpropagation-implementation/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق الانتشار العكسي المصفوفي لدفعة `(B, D)` ومشتقتي `SiLU/GELU` + `55 د` بناء المسار الخلفي اليدوي ومطابقة `torch.autograd.grad` لكل المعاملات والمدخلات + `40 د` بناء `torch.autograd.Function` مخصص واجتياز `gradcheck` في `float64` + `35 د` تحدي `# TODO` وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 03 — دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/manual_backprop_gradcheck.py`](examples/manual_backprop_gradcheck.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_backprop_checkpoint.py`](tests/test_backprop_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

كتابة انتشار عكسي لعينة واحدة (`batch = 1`) وفحص `W1` وحدها لا يكشف أخطاء التبديل (`Transpose`) ولا أخطاء القسمة على حجم الدفعة $B$ ولا أخطاء تجميع الانحيازات عبر محور الدفعة ولا تدرج المدخلات $\nabla_X$ المطلوب لتسلسل الطبقات العميقة! في الواقع الهندسي تتعامل جميع الطبقات الإنتاجية مع موترات دفعية `(B, D)` ومشتقات دقيقة لدوال تفعيل ناعمة مثل `SiLU` و`GELU`، ويكون التحقق الصارم عبر **`torch.autograd.grad`** والفروق المنتهية المركزية و**`torch.autograd.gradcheck`** في دقة `float64` هو الضمان الوحيد لصحة أي نواة أو عملية مخصصة.

تبني هذه المحطة نظام اشتقاق وتحقق مصفوفي كامل باستخدام `PyTorch`:
- **انتشار عكسي دفعي `(B=16, D)` كامل بدون حلقات `for`:** اشتقاق وتنفيذ المسار الخلفي لشبكة `Linear -> SiLU/GELU -> Linear -> CrossEntropyLoss` مع مطابقة **`torch.autograd.grad`** على **جميع المعاملات (`W1` و`b1` و`W2` و`b2`) والمدخلات `X`** بدقة `< 1e-6`.
- **تحقق الفروق المنتهية المركزية (`float64`):** اختبار كل عنصر في الموترات الخمسة أمام الفروق المنتهية المركزية بدقة نسبية `< 1e-7`.
- **بناء `torch.autograd.Function` مخصص (`BatchedLinearSiLUFunction`):** دمج التحويل الخطي مع تفعيل `SiLU` داخل دالتَي `forward` و`backward` مع `ctx.save_for_backward` والتحقق منه عبر **`torch.autograd.gradcheck`** في دقة `float64` على جميع المدخلات والأوزان والانحيازات.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **معظم الشبكات والطبقات القياسية** | **الاعتماد على `PyTorch Autograd` مع `torch.compile` للدمج التلقائي** | اكتب `torch.autograd.Function` فقط عند دمج نواة `Triton/CUDA` أو اشتقاق دالة غير قابلة للتفاضل تلقائياً | إعادة كتابة `backward()` يدوياً ببايثون لعمليات خطية قياسية (أبطأ وأعرض للأخطاء) |
| **التحقق من صحة أي `backward()` مخصص** | **`torch.autograd.gradcheck` بدقة `torch.float64` على جميع المدخلات والأوزان** | أضف `gradgradcheck` إذا كنت تحتاج مشتقات من الرتبة الثانية (`Hessian / WGAN-GP`) | الاكتفاء بفحص تدرج وزن واحد (`W1`) أو تشغيل `gradcheck` على `float32` |
| **توفير ذاكرة تفعيلات المسار الأمامي** | **`torch.utils.checkpoint.checkpoint` (إعادة حساب التفعيلات) أو حفظ الموترات الضرورية فقط** | احفظ النتائج الوسيطة الصغيرة مثل `sig` في `ctx.save_for_backward` لتجنب إعادة حساب `exp` | تخزين موترات عملاقة غير لازمة في `ctx` أو ربط `ctx` بموترات لا تمر عبر `save_for_backward` |
| **مشتقة `Softmax + CrossEntropy`** | **استخدام الصيغة المدمجة $\frac{1}{B}(P - Y)$ أو `F.cross_entropy`** | طبّق مصفوفة جاكوبيان `Softmax` الكاملة فقط إذا لم تكن الخسارة لوغاريتمية (`MSE` على احتمالات) | تفكيك مشتقة `Softmax` و`Log` منفصلتين مما يضاعف خطأ التقريب والزمن |

> **متى تكتب `torch.autograd.Function` مخصصاً بدلاً من الاعتماد على `autograd` التلقائي؟**
> في الغالبية العظمى (`> 95%`) من المهام الحديثة، يكفي تركيب عمليات `PyTorch` القياسية مع `torch.compile` ليولّد المترجم نوى خلفية مدمجة وسريعة دون سطر واحد من الاشتقاق اليدوي. الجأ إلى كتابة **`torch.autograd.Function`** مخصص في أربع حالات هندسية محددة فقط: **(1)** تغليف نواة حسابية مخصصة مكتوبة عبر **`Triton`** أو **`CUDA/C++`** مثل `FlashAttention` أو `Fused RMSNorm`، **(2)** استبدال مسار خلفي غير مستقر عددياً بصيغة جبرية مختزلة ومستقرة، **(3)** تمرير تدرجات تقريبية مثل **`Straight-Through Estimator (STE)`** في التكميم (`Quantization-Aware Training`)، و**(4)** تخفيض ذاكرة `VRAM` عبر إعادة حساب (`Recomputation`) تفعيلات وسطية يدوياً أثناء التمرير الخلفي؛ وفي كل هذه الحالات يظل اجتياز **`torch.autograd.gradcheck`** بدقة `float64` شرطاً غير قابل للتفاوض.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["X (B, D)"] --> L1["Z1 = X W1 + b1"]
    L1 --> ACT["A1 = phi(Z1)<br/>SiLU / GELU"]
    ACT --> L2["Z2 = A1 W2 + b2"]
    L2 --> CE["L = CrossEntropy(Z2, y)"]
    CE -. "dZ2 = (1/B)(P - Y)" .-> BL2["dW2 = A1^T dZ2<br/>dA1 = dZ2 W2^T"]
    BL2 -. "dZ1 = dA1 * phi'(Z1)" .-> BACT["Activation Jacobian"]
    BACT -. "dW1 = X^T dZ1<br/>dX = dZ1 W1^T" .-> BL1["All 5 Tensors Verified<br/>vs autograd + gradcheck"]
```

### 1. معادلات الانتشار العكسي لدفعة `(B, D)`

لشبكة من طبقتين بأبعاد $X \in \mathbb{R}^{B \times D}$ و$W_1 \in \mathbb{R}^{D \times H}$ و$W_2 \in \mathbb{R}^{H \times C}$:

$$Z_1 = X W_1 + b_1, \qquad A_1 = \phi(Z_1), \qquad Z_2 = A_1 W_2 + b_2, \qquad P = \text{softmax}(Z_2)$$

يكون التدرج المدمج لدالة الخسارة `Softmax + CrossEntropy` على متوسط الدفعة $B$:

$$\frac{\partial \mathcal{L}}{\partial Z_2} = \frac{1}{B}(P - Y)$$

حيث $Y \in \{0, 1\}^{B \times C}$ تمثيل `One-Hot` للتسميات الحقيقية. ومن قاعدة السلسلة المصفوفية نحصل على تدرجات الطبقة الثانية:

$$\nabla_{W_2} = A_1^\top \nabla_{Z_2}, \qquad \nabla_{b_2} = \sum_{b=1}^{B} (\nabla_{Z_2})_{b,:}, \qquad \nabla_{A_1} = \nabla_{Z_2} W_2^\top$$

### 2. جاكوبيان التفعيل (`SiLU` و`GELU`) وتدرجات الطبقة الأولى والمدخلات

تُطبّق مشتقة التفعيل عنصرياً عبر ضرب هادامار ($\odot$):

$$\nabla_{Z_1} = \nabla_{A_1} \odot \phi'(Z_1)$$

حيث مشتقة **`SiLU`** ومشتقة **`GELU`** الدقيقتان هما:

$$\phi'_{\text{SiLU}}(z) = \sigma(z)\bigl(1 + z\,(1 - \sigma(z))\bigr), \qquad \phi'_{\text{GELU}}(z) = \Phi(z) + z \cdot \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$$

ثم نستخرج تدرجات الأوزان والانحياز والمدخلات $\nabla_X$ اللازمة لأي طبقة سابقة:

$$\nabla_{W_1} = X^\top \nabla_{Z_1}, \qquad \nabla_{b_1} = \sum_{b=1}^{B} (\nabla_{Z_1})_{b,:}, \qquad \nabla_X = \nabla_{Z_1} W_1^\top$$

---

## 3. أعطال الانتشار العكسي الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان القسمة على حجم الدفعة $B$** | تضخّم جميع التدرجات بمقدار $B$ ضعف مقارنة بدالة `F.cross_entropy` | كتابة `P - Y` بدلاً من `(P - Y) / B` في `dZ2` | مطابقة `reduction="mean"` بالقسمة الصريحة على `B` والتحقق عبر `autograd.grad` |
| **2. خطأ تبديل المصفوفة (`Transpose`) في المصفوفات المربعة** | تمر العملية دون خطأ أبعاد لكن الخسارة تصعد بدلاً من أن تهبط | عكس `W2.T` أو تبديل ترتيب الضرب `A1.T @ dZ2` | اختبار `gradcheck` دائماً على أبعاد غير مربعة مختلفة (`B=4, D=6, H=12, C=4`) |
| **3. تشغيل `gradcheck` بدقة `float32`** | فشل زائف لاختبار `gradcheck` رغم صحة المعادلات الرياضية | أخطاء إلغاء الفاصلة العائمة عند `eps = 1e-6` في `float32` | تحويل المدخلات والأوزان إلى `torch.float64` قبل استدعاء `torch.autograd.gradcheck` |
| **4. نسيان تدرج المدخلات $\nabla_X$ في `Function` مخصص** | فشل تدريب الطبقات السابقة بصمت أو خطأ `RuntimeError` | إرجاع `None` مكان `grad_x` رغم أن `x.requires_grad` صحيح | حساب وإرجاع `grad_x = dz @ weight.T` وفحص جميع المدخلات معاً في `gradcheck` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمشاهدة **الرسم التشخيصي المدمج (`image/png`)** الذي يعرض الأخطاء النسبية بين المسار اليدوي و`Autograd` والفروق المنتهية عبر الموترات الخمسة (`X` و`W1` و`b1` و`W2` و`b2`) إلى جانب معايير التدرج، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/manual_backprop_gradcheck.py --out /tmp/sdc_t03_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_backprop_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Stanford CS231n — Backpropagation & Intuitions](https://cs231n.github.io/optimization-2/) — التحليل المصفوفي لتدفق التدرجات عبر البوابات الحسابية وتبديل المصفوفات.
- [PyTorch Documentation — Extending PyTorch (torch.autograd.Function)](https://docs.pytorch.org/docs/stable/notes/extending.html) — الدليل الرسمي لكتابة دوال `forward` و`backward` مخصصة وإدارة `ctx.save_for_backward`.
- [PyTorch Documentation — torch.autograd.gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html) — التوثيق الرسمي للتحقق العددي من مصفوفات جاكوبيان في دقة `float64`.
- [PyTorch Documentation — Autograd Mechanics](https://docs.pytorch.org/docs/stable/autograd.html) — آلية بناء الرسم الحسابي الديناميكي وتدفق التدرجات في `PyTorch`.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Backpropagation, Intuitively (Ch. 3)](https://www.youtube.com/watch?v=Ilg3gGewQ5U) *(EN — الحدس البصري لتوزيع الخطأ عبر طبقات الشبكة العصبية)*.
- [3Blue1Brown — Backpropagation Calculus (Ch. 4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) *(EN — الاشتقاق الرياضي وقاعدة السلسلة في الانتشار العكسي)*.
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN — تطبيق عملي لبناء التفاضل العكسي من الصفر مع التحقق الرقمي)*.

---

[المحطة السابقة: دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حلقات التدريب في PyTorch](../05-training-loops/README.md)
