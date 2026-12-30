[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات PyTorch 2.x وتدفقات GPU](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md)

---

# المحطة 01 — `Tensors and autodiff` | الموترات والتفاضل التلقائي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01-tensors-and-autodiff/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` هندسة الذاكرة والخطوات `Strides` وقواعد `VJP` + `45 د` مختبر `torch.Tensor` و`einsum` وفخاخ `Autograd` + `30 د` تحدي المتعلّم `# TODO` لبناء دالة خسارة محصّنة ضد البث الصامت + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [محطة صفر: بايثون والجبر الخطي والتفاضل](../../../../00-station-zero/README.md) · [المسار 02 — تعلّم الآلة](../../../02-machine-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tensor_autodiff_engine.py`](examples/tensor_autodiff_engine.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_tensors_autodiff_checkpoint.py`](tests/test_tensors_autodiff_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنهار معظم أخطاء التعلّم العميق المبكرة بصمت قبل أن تصل إلى المعمارية أصلاً: فرق شكل بسيط مثل طرح `(B, 1)` من `(B,)` يتحوّل عبر **البث الصامت (`Silent Broadcasting`)** إلى مصفوفة خارجية `(B, B)` تضخّم خسارة `MSE` قرابة ألف ضعف دون إطلاق أي استثناء! كما أن عدم فهم علاقة الموتر بمخزن الذاكرة (`Storage` و`Strides`) يؤدي إلى نسخ خفية تستهلك ذاكرة `VRAM`، فيما تسبب فخاخ `torch.autograd` الثلاثة (التعديل في المكان `In-place Mutation`، قطع الرسم البياني عبر `.detach()`، وتراكم مراجع الرسم البياني داخل الحلقات) إما انهيار التدريب أو استنزاف الذاكرة حتى `OOM`.

تستبدل هذه المحطة أي نماذج تعليمية مصفوفية بدائية بعمل هندسي مباشر على **`torch.Tensor`** و**`torch.autograd`** مع محرّك قياسي مدمج (`Value`) مصحّح عند القوى الصفرية (`0**p` حيث `p < 1`) للتحقق الحدسي:
- **هندسة ذاكرة الموتر (`Strides` و`Storage Offset` و`einsum`):** إثبات أن `.view()` عملية صفرية النسخ (`Zero-Copy`) تتشارك مؤشر الذاكرة `.data_ptr()`، بينما يقلب `.transpose()` الخطوات (`Strides`) دون نسخ ويُنشئ `.contiguous()` مخزناً جديداً، ثم مطابقة `torch.einsum("bik,bkj->bij", a, b)` مع `torch.bmm` بدقة آلة.
- **مقارنة صيغ الدقة العددية (`float32` مقابل `bfloat16` و`float16`):** قياس خطأ التقريب النسبي (`Mantissa Error`) وإثبات طفوح `float16` عند `70,000` وانحداره للصفر عند `1e-8` (دون الحد الفرعي `5.96e-8`) بينما يحافظ `bfloat16` على المدى الديناميكي الواسع.
- **كاشف البث الصامت (`Silent Broadcasting Guard`):** إعادة إنتاج كارثة `(B, 1) - (B,) -> (B, B)` وإثبات تضخيم خسارة `MSE` بأكثر من `900` ضعف، ثم فرض حارس أبعاد صارم (`safe_mse_loss`).
- **التحقق التحليلي والعددي وفخاخ `Autograd` الثلاثة:** التحقق من التدرجات عبر **`torch.autograd.gradcheck`** بدقة `float64` (بفارق `< 1e-8` أمام الفروق المركزية)، مع إعادة إنتاج حتمية لفخ التعديل في المكان (`RuntimeError`) وفخ قطع التدرج وفخ تسريب الرسم البياني مقابل `.detach().item()`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **دقة التدريب الافتراضية (`Dtype`)** | **`bfloat16` عبر `AMP` على بطاقات حديثة (`Ampere+`) أو `float32` على `CPU`** | استخدم `float16` مع `GradScaler` فقط على بطاقات قديمة (`T4` / `V100`) لا تدعم `bfloat16` عتادياً | تدريب `float16` خام دون تحجيم التدرجات أو استخدام `float64` في التدريب الإنتاجي |
| **إعادة التشكيل وضرب الموترات الدفعي** | **`.reshape()` و`torch.einsum` للوضوح الصريح في الأبعاد** | استخدم `.view()` عندما تشترط صفرية النسخ صراحةً وتريد فشلاً فورياً عند عدم التلاصق | ترك عمليات البث الضمني دون التحقق الصريح من تطابق الأبعاد عند دالة الخسارة |
| **تراكم التدرجات عبر الدفعات (`Gradient Accumulation`)** | **تصفير التدرجات عبر `zero_grad(set_to_none=True)` بعد كل خطوة تحديث فعلية** | اجمع التدرجات عمداً عبر $k$ دفعات مصغّرة مع قسمة الخسارة على $k$ عند محدودية `VRAM` | نسيان `zero_grad()` أو جمع كائن `loss` الحي داخل سجل المقاييس دون `.detach().item()` |
| **التحقق من طبقة أو عملية اشتقاق مخصصة** | **`torch.autograd.gradcheck` بدقة `torch.float64` قبل الدمج** | اعتمد الفروق المنتهية المحدودة فقط على عينات صغيرة لتسريع الاختبار | افتراض صحة `backward()` المخصّص بناءً على هبوط الخسارة العيني فقط |

> **متى لا تستخدم `float16` دون `GradScaler`؟**
> يمتلك تنسيق `IEEE float16` خمسة بتات فقط للأسّ (`Exponent`)، ما يحصر أكبر عدد موجب عند `65,504` وأصغر عدد طبيعي عند `6.1e-5`. لذلك **لا تستخدم `float16` أبداً في التدريب دون `torch.amp.GradScaler`**؛ لأن التدرجات الصغيرة (`< 1e-5`) تنحدر فوراً إلى الصفر (`Gradient Underflow`) فيتجمّد التعلّم، أو تطفح التفعيلات الكبيرة إلى `Inf/NaN`. إذا كانت بطاقتك تدعم **`bfloat16`** (ثمانية بتات للأسّ مطابقة لنطاق `float32`) فاجعله خيارك الأول بلا `GradScaler`، وإلا فاستخدم `float16 + GradScaler` دائماً!

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    MEM["Storage 1D + Strides<br/>عنونة صفرية النسخ"] --> FWD["Forward Pass<br/>بناء الرسم البياني الديناميكي (DAG)"]
    FWD --> SHAPE["حارس الأبعاد الصريح<br/>منع البث الصامت (B,1)-(B,)"]
    SHAPE --> LOSS["خسارة قياسية L"]
    LOSS --> VJP["Reverse-Mode Autodiff (VJP)<br/>backward() + gradcheck"]
    VJP --> ZERO["zero_grad(set_to_none=True)<br/>قبل خطوة التحديث التالية"]
```

### 1. عنونة الموتر في الذاكرة عبر الخطوات (`Strides` و`Storage Offset`)

يُخزَّن الموتر متعدد الأبعاد في `PyTorch` داخل مخزن خطي أحادي البعد `Storage`، ويُحسب موقع أي عنصر عند الفهرس $(i_0, i_1, \dots, i_{d-1})$ بالمعادلة الدقيقة:

$$\text{index}(i_0, \dots, i_{d-1}) = \text{offset} + \sum_{k=0}^{d-1} i_k \cdot s_k$$

حيث $\text{offset}$ هو `storage_offset()` و$s_k$ هي الخطوة `stride(k)`. لذلك ينقل `.transpose(0, 1)` المصفوفة $(4, 6)$ ذات الخطوات $(6, 1)$ إلى $(6, 4)$ بخطوات $(1, 6)$ دون نسخ بايت واحد، بينما يضطر `.contiguous()` لتخصيص مخزن متلاصق جديد بخطوات $(4, 1)$.

### 2. قاعدة السلسلة العكسية وجداء المتجه بالجاكوبي (`VJP`)

في الاشتقاق التلقائي العكسي (`Reverse-Mode Autodiff`) يحسب `PyTorch` لكل عقدة $y = f(x)$ جداء متجه التدرج الوارد $v = \frac{\partial L}{\partial y}$ في مصفوفة جاكوبي المحلية $J_f(x)$ دون بناء المصفوفة الكاملة في الذاكرة:

$$\frac{\partial L}{\partial x} = v^\top J_f(x) = \left(\frac{\partial L}{\partial y}\right)^\top \frac{\partial f(x)}{\partial x}$$

وتتحقق دالة `torch.autograd.gradcheck` في دقة `float64` من تطابق هذا الاشتقاق التحليلي مع الفروق المركزية المنتهية:

$$\frac{\partial L}{\partial x_j} \approx \frac{L(x + \varepsilon e_j) - L(x - \varepsilon e_j)}{2\varepsilon}, \qquad \varepsilon = 10^{-6}$$

### 3. حدود الدقة العددية بين `float32` و`bfloat16` و`float16`

| التنسيق | بتات الأسّ (`Exponent`) | بتات الجزء العشري (`Mantissa`) | إبسيلون الآلة التقريبي ($\epsilon_{\text{mach}}$) | أكبر قيمة موجبة |
| :--- | :---: | :---: | :---: | :---: |
| **`float32`** | `8` | `23` | $\approx 1.19 \times 10^{-7}$ | $\approx 3.40 \times 10^{38}$ |
| **`bfloat16`** | `8` | `7` | $\approx 7.81 \times 10^{-3}$ | $\approx 3.39 \times 10^{38}$ |
| **`float16`** | `5` | `10` | $\approx 9.77 \times 10^{-4}$ | $65{,}504$ |

---

## 3. أعطال الموترات و`Autograd` الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. البث الصامت في دالة الخسارة** | هبوط بطيء للخسارة وتوقّعات متوسّطة منهارة رغم عدم وجود خطأ برمجي | طرح `(B, 1)` من `(B,)` يولّد مصفوفة `(B, B)` بدلاً من متجه `(B,)` | فرض `assert preds.shape == targets.shape` داخل دالة الخسارة دائماً |
| **2. التعديل في المكان (`In-place Mutation`)** | `RuntimeError: modified by an inplace operation` أثناء `backward()` | استدعاء عملية تنتهي بالرمز `_` مثل `y.add_(1)` على تفعيل محفوظ لحساب التدرج | استخدام العمليات غير المدمّرة (`y = y + 1`) في مسار الاشتقاق |
| **3. تسريب الرسم البياني داخل الحلقات** | تضاعف استهلاك الذاكرة كل خطوة حتى `OOM` | كتابة `total_loss += loss` يحتفظ بكامل سلسلة `grad_fn` لكل دفعة | تحويل المقاييس دائماً عبر `loss.detach().item()` قبل التخزين أو الطباعة |
| **4. انفجار القوى الصفرية (`0**p`)** | `ZeroDivisionError` أو `NaN` في مشتقة $\sqrt{x}$ عند $x = 0$ | تقييم $p \cdot x^{p-1}$ عند $x=0$ و$p < 1$ يولّد قسماً على صفر | إضافة حارس مشتقة محدود أو إزاحة آمنة $\sqrt{x + \varepsilon}$ |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يقارن أخطاء `float32/bfloat16/float16` وتضخّم خسارة البث الصامت مقابل دقة `gradcheck`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/tensor_autodiff_engine.py --out /tmp/sdc_t03_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_tensors_autodiff_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — Autograd Mechanics](https://docs.pytorch.org/docs/stable/autograd.html) — المرجع الرسمي لآلية الرسم البياني الديناميكي والنسخ في المكان وتراكم التدرجات عبر الدفعات.
- [PyTorch Documentation — Tensors & Memory Layout](https://docs.pytorch.org/docs/stable/tensors.html) — التوثيق الرسمي لأنواع الموترات والخطوات (`Strides`) والعمليات الدفعية.
- [Andrej Karpathy — micrograd](https://github.com/karpathy/micrograd) — أبسط تنفيذ مفتوح المصدر لمحرّك تفاضل تلقائي قياسي يرسّخ حدس قاعدة السلسلة.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN — بناء محرّك التفاضل التلقائي من الصفر لفهم رسم العمليات الحسابية وقاعدة السلسلة)*.
- [3Blue1Brown — But What Is a Neural Network? (Ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) *(EN — الحدس البصري للمتجهات والطبقات وتمثيل المدخلات في الشبكات العصبية)*.

---

[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات PyTorch 2.x وتدفقات GPU](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md)
