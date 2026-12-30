[المحطة السابقة: أساسيات PyTorch 2.x وتدفقات GPU](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md)

---

# المحطة 02 — `Neural network fundamentals` | أساسيات الشبكات العصبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/02-neural-network-fundamentals/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` اشتقاق تباين `Xavier/Glorot` و`Kaiming/He` ودوال `GELU/SiLU/SwiGLU` + `45 د` مختبر شبكة `12` طبقة وظاهرة موت `ReLU` + `30 د` تحدي المتعلّم `# TODO` لبناء كتلة `SwiGLU` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 01b — أساسيات PyTorch 2.x وتدفقات GPU](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mlp_forward_activations.py`](examples/mlp_forward_activations.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_nn_fundamentals_checkpoint.py`](tests/test_nn_fundamentals_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنهار الشبكات العصبية العميقة قبل أول خطوة تحسين إن لم يُضبط **تباين التفعيلات والتدرجات عبر العمق**: فالتهيئة الصغيرة جداً تُتلاشي الإشارة أسياً إلى الصفر، والتهيئة الكبيرة جداً تُفجّرها أو تُشبع الدوال، بينما ينهار الخطأ التاريخي الشائع بخلط صيغة `LeCun` ($\sqrt{1/n_{\text{in}}}$) مع صيغة **`Glorot/Xavier`** الحقيقية ($\sqrt{2/(n_{\text{in}}+n_{\text{out}})}$) عند الطبقات المستطيلة غير المربعة! كما تعاني دالة `ReLU` الكلاسيكية من **ظاهرة العصبونات الميتة (`Dying ReLU`)** عند تعرّض الانحياز لصدمة سالبة كبيرة أو معدل تعلّم مفرط، وهو ما دفع المعماريات الحديثة (`LLaMA` و`Gemma` و`Qwen`) إلى اعتماد **`GELU`** و**`SiLU`** وكتل التغذية البوابية **`SwiGLU`**.

تصحّح هذه المحطة صيغة `Glorot/Xavier` بالكامل وتبني مختبر `PyTorch` قياسي عبر شبكات حقيقية (`nn.Module`):
- **مختبر استقرار التباين عبر `12` طبقة:** مقارنة التهيئة الصغيرة السيئة (`std=0.05` — تلاشي التفعيلات إلى `< 1e-6`) والتهيئة الكبيرة السيئة (`std=0.50` — انفجار إلى `> 1e5`) مقابل **`Xavier/Glorot`** مع `Tanh` و**`Kaiming/He`** مع `ReLU` حيث يبقى انحراف التفعيلات والتدرجات الخلفية مستقراً ضمن رتبة $O(1)$.
- **إعادة إنتاج ظاهرة `Dying ReLU` كمياً:** تعريض الطبقة المخفية لصدمة انحياز سالبة وقياس نسبة العصبونات الميتة (`Dead Neuron Fraction`)؛ فتبلغ **`100%`** مع `ReLU` مقابل **`0%`** مع `GELU` و`SiLU` و`SwiGLU`.
- **بناء ومقارنة كتلة `SwiGLU` الفعلية:** تنفيذ $\text{SwiGLU}(x) = (\text{SiLU}(x W_g) \odot (x W_v)) W_o$ ومقارنة دقتها وعدد معاملاتها أمام `ReLU` و`GELU` و`SiLU` على مسألة تصنيف غير خطية (`Concentric Ring-XOR`) مدربة عبر `AdamW` و`CrossEntropyLoss`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **دالة التفعيل في طبقات `MLP` و`Transformers`** | **`GELU` أو `SiLU`، وكتلة `SwiGLU` داخل `FFN` للنماذج الحديثة** | استخدم `ReLU` في الشبكات الالتفافية الخفيفة أو بيئات النشر الطرفية المقيّدة بالحساب | استخدام `Sigmoid` أو `Tanh` في الطبقات المخفية العميقة (تُشبع التدرجات سريعاً) |
| **تهيئة الأوزان للطبقات الخطية** | **`Kaiming/He` مع `ReLU/SiLU/GELU`، و`Xavier/Glorot` مع `Tanh/Linear`** | أضف `LayerNorm/RMSNorm` والوصلات المتبقية (`Residual`) عند تجاوز `8` طبقات | تهيئة الأوزان بالأصفار (فشل كسر التناظر) أو الخلط بين صيغة `LeCun` وصيغة `Glorot` |
| **طبقة الإخراج للتصنيف متعدد الفئات** | **إرجاع قيم خام (`Logits`) وتمريرها مباشرة إلى `nn.CrossEntropyLoss`** | طبّق `torch.softmax(logits, dim=-1)` عند الاستدلال والعرض الاحتمالي فقط | تطبيق `Softmax` داخل `forward()` ثم تمريره إلى `CrossEntropyLoss` (تطبيق مزدوج مدمّر) |
| **موازنة معاملات `SwiGLU`** | **تقليص البعد الداخلي إلى $\approx \frac{2}{3} d_{\text{ff}}$ لتعويض المصفوفة الثالثة** | أبقِ البعد الكامل إذا لم تكن ميزانية الذاكرة أو `FLOPs` مقيّدة | مضاعفة المعاملات بغير قصد عند استبدال طبقتي `MLP` بثلاث مصفوفات `SwiGLU` |

> **متى تكتفي بنموذج `MLP` بسيط أو `GBDT` بدلاً من شبكة عميقة؟**
> على **البيانات الجدولية المهيكلة (`Tabular Data`)** ذات الأحجام الصغيرة والمتوسطة (`< 100k` صف) والميزات المختلطة (رقمية وفئوية وقيم مفقودة)، تتفوّق أشجار التعزيز التدرجي (**`LightGBM` / `CatBoost` / `XGBoost`**) عادةً على الشبكات العصبية العميقة بدقة أعلى وتدريب أسرع بمئات المرات وضبط أبسط! احتفظ بالشبكات العميقة عندما تتعامل مع إشارات غير مهيكلة (نصوص، صور، صوت، تسلسلات طويلة) أو بيانات ضخمة بملايين الصفوف تتطلب تعلّم تمثيلات (`Representation Learning`) متداخلة، وابدأ دوماً بأبسط خط أساس (`Baseline`) قابل للقياس.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["مدخلات x بمدى O(1)"] --> INIT["تهيئة حافظة للتباين<br/>Xavier (Tanh) أو Kaiming (ReLU)"]
    INIT --> LIN["تحويل خطي z = xW + b"]
    LIN --> ACT["تفعيل غير خطي<br/>ReLU / GELU / SiLU / SwiGLU"]
    ACT --> LOGITS["طبقة الإخراج (Logits خام)"]
    LOGITS --> LOSS["CrossEntropyLoss<br/>تدرجات مستقرة عبر 12 طبقة"]
```

### 1. اشتقاق التهيئة الحافظة للتباين (`Xavier/Glorot` مقابل `Kaiming/He`)

لطبقة خطية $y = W x$ ذات أوزان ومدخلات مستقلة بمتوسط صفري، يساوي تباين كل مخرج خطي:

$$\text{Var}(y) = n_{\text{in}} \cdot \text{Var}(w) \cdot \text{Var}(x)$$

- **صيغة `Glorot / Xavier` (المتوافقة مع `Tanh` و`Linear`):** لموازنة التباين في التمريرين الأمامي ($n_{\text{in}}$) والخلفي ($n_{\text{out}}$) معاً نأخذ المتوسط التوافقي:

$$\text{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}}, \qquad \sigma_{\text{Xavier}} = \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$$

  *(لاحظ أن الصيغة القديمة $\sqrt{1/n_{\text{in}}}$ هي تهيئة **`LeCun`** وليست `Glorot/Xavier`، وتختلفان بوضوح في كل طبقة غير مربعة مثل `128 -> 32`!)*

- **صيغة `Kaiming / He` (المتوافقة مع عائلة `ReLU`):** لأن `ReLU` يصفّر نصف التوزيع المتماثل حول الصفر يفقد المخرج نصف التباين، فنعوّض ذلك بمعامل `2`:

$$\text{Var}(w) = \frac{2}{n_{\text{in}}}, \qquad \sigma_{\text{Kaiming}} = \sqrt{\frac{2}{n_{\text{in}}}}$$

### 2. دوال التفعيل الحديثة وكتلة `SwiGLU`

$$\text{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left(1 + \text{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right), \qquad \text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

$$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_g) \odot (x W_v)\right) W_o$$

توفر `GELU` و`SiLU` انحداراً ناعماً غير صفري للمدخلات السالبة القريبة من الصفر فتعالج مشكلة العصبونات الميتة، بينما تضيف `SwiGLU` بوابة ضربية تتحكم ديناميكياً بتدفق الميزات في كل موضع.

---

## 3. أعطال الشبكات العصبية الأساسية ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تلاشي أو انفجار التفعيلات عبر العمق** | انحراف الطبقة الأخيرة `< 1e-5` أو `NaN/Inf` في الخطوة الأولى | تهيئة أوزان عشوائية بتباين خاطئ لا يراعي `fan_in`/`fan_out` | استخدام `nn.init.kaiming_normal_` مع `ReLU/SiLU` و`xavier_normal_` مع `Tanh` |
| **2. ظاهرة العصبونات الميتة (`Dying ReLU`)** | توقّف نسبة كبيرة من العصبونات عن إخراج أي قيمة موجبة (`grad = 0` للأبد) | انحياز سالب حاد أو معدل تعلّم مفرط يدفع `z < 0` لكل العينات | خفض معدل التعلّم أو التحول إلى `GELU` / `SiLU` / `SwiGLU` |
| **3. فشل كسر التناظر (`Zero Init`)** | جميع العصبونات المخفية تملك الأوزان والتدرجات نفسها طوال التدريب | تهيئة جميع أوزان الطبقة الخطية بقيمة متماثلة (`0.0`) | تهيئة الأوزان عشوائياً (`He/Xavier`) والاكتفاء بتصفير الانحياز `bias` |
| **4. تطبيق `Softmax` مرتين مع الخسارة** | بطء حاد في التقارب وتشويه مقياس التدرجات | استدعاء `F.softmax` داخل النموذج ثم تمرير الناتج إلى `nn.CrossEntropyLoss` | إرجاع `logits` خام من `forward()` وترك `CrossEntropyLoss` تطبق `LogSoftmax` داخلياً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تعرض مسار تباين التفعيلات والتدرجات عبر `12` طبقة ومقارنة دقة ومعدل العصبونات الميتة بين `ReLU` و`GELU` و`SiLU` و`SwiGLU`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/mlp_forward_activations.py --out /tmp/sdc_t03_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_nn_fundamentals_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Tutorials — Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) — التوثيق التطبيقي لبناء الطبقات الخطية ودوال التفعيل داخل `nn.Module`.
- [PyTorch Documentation — torch.nn.init](https://docs.pytorch.org/docs/stable/nn.init.html) — المرجع الرياضي الرسمي لتهيئات `Xavier/Glorot` و`Kaiming/He` في `PyTorch`.
- [He et al. — Delving Deep into Rectifiers (Kaiming Init)](https://arxiv.org/abs/1502.01852) — الورقة التأسيسية لاشتقاق تهيئة `Kaiming/He` الحافظة للتباين مع `ReLU`.
- [Shazeer — GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) — الورقة المرجعية لكتلة `SwiGLU` المستخدمة في النماذج اللغوية الحديثة.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Neural Networks & Transformers Series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) *(EN — السلسلة البصرية المرجعية لفهم الطبقات الخطية واللاخطية وتمثيل الميزات)*.
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN — تطبيق عملي متكامل لبناء الشبكات العصبية وتدريبها باستخدام `PyTorch`)*.

---

[المحطة السابقة: أساسيات PyTorch 2.x وتدفقات GPU](../01b-pytorch-2x-foundations-and-gpu-workflows/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md)
