[الوحدة السابقة: الجبر الخطي للذكاء الاصطناعي](../11-linear-algebra-for-ai/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: الاحتمالات والإحصاء ونظرية المعلومات](../13-probability-statistics-and-info-theory/README.md)

# التفاضل والتدرجات والتحسين (قاعدة السلسلة، فحص التدرجات، و`SGD` مقابل `Momentum` مقابل `AdamW`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/12-calculus-and-optimization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | الأساس الرياضي للذكاء الاصطناعي (`Mathematical Foundations for AI`) — دفتر Colab تفاعلي (`Colab Notebook` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` المشتقات الجزئية والياكوبيان وقاعدة السلسلة والتحدب ونقاط السرج ورقم الشرط + `45 د` تنفيذ `gradcheck` ومسارات `SGD/Momentum/AdamW` البصرية + `35 د` إكمال تحدي `# TODO` للانتشار الخلفي والتحسين + `35 د` بوابة `--out` و`pytest`) |
| **المتطلبات السابقة** | [الوحدة 08 — NumPy وPandas](../08-numpy-and-pandas/README.md) · [الوحدة 10 — تصوير البيانات](../10-data-visualization/README.md) · [الوحدة 11 — الجبر الخطي](../11-linear-algebra-for-ai/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/optimization_lab.py`](examples/optimization_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_calculus_checkpoint.py`](tests/test_calculus_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تعلّم أي نموذج ذكاء اصطناعي — من الانحدار اللوجستي حتى النماذج اللغوية العملاقة (`LLMs`) — يختزل في حل مسألة تحسين عددية عالية الأبعاد: كيف نعدّل ملايين الأوزان $\mathbf{w}$ لتقليل دالة الخسارة $\mathcal{L}(\mathbf{w})$ دون تذبذب متفجّر (`Divergence`) ودون التوقف عند **نقطة سرج (`Saddle Point`)** أو التعرّج البطيء داخل **وادٍ سيئ التكييف (`Ill-Conditioned Valley`)**؟ وحين تكتب طبقة مخصصة أو دالة خسارة جديدة، فإن خطأ إشارة واحداً في **الانتشار الخلفي (`Backpropagation`)** قد يجعل النموذج "يتدرب" بصمت بأداء رديء لولا اختبار **فحص التدرجات بالفروق المنتهية المتمركزة (`Centered Finite-Difference Gradcheck`)**.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- الربط المباشر بين **المشتقات الجزئية (`Partial Derivatives`)** و**متجه التدرج (`Gradient`)** و**مصفوفة ياكوبي (`Jacobian`)** و**قاعدة السلسلة (`Chain Rule`)** كعمود فقري رياضي للانتشار الخلفي (`Backpropagation`).
- برمجة الانتشار الخلفي التحليلي لشبكة عصبية ثنائية الطبقات (`2-Layer tanh MLP`) في `NumPy` والتحقق منه عبر **`gradcheck`** بدقة نسبية أقل من $10^{-7}$.
- تشخيص الفرق الهندسي بين **الدالة المحدبة (`Convex`)** و**نقطة السرج (`Saddle Point`)** وقياس أثر **رقم الشرط (`Condition Number` $\kappa$)** على تذبذب `SGD`.
- مقارنة مسارات التقارب لخوارزميات **`SGD`** و**`SGD + Momentum`** و**`AdamW`** (بتناقص الأوزان المفصول `Decoupled Weight Decay`) بصرياً على خطوط الكنتور ومنحنى الخسارة اللوغاريتمي.
- اجتياز جميع اختبارات [`tests/test_calculus_checkpoint.py`](tests/test_calculus_checkpoint.py) بنسبة `100%` وتصدير مخطط المسارات عبر `--out`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر المحسِّن (`Optimizer`) وطريقة التحقق من التدرجات وفق معمارية النموذج ومرحلة التطوير:

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تدريب المحوّلات (`Transformers`) والنماذج اللغوية وضبط `LoRA`** | **`AdamW`** مع جدولة `Warmup + Cosine Decay` وتقليم التدرجات (`Gradient Clipping`) | جرّب `Muon` أو `SGD + Momentum` في بعض معماريات الرؤية (`ResNet`/`ConvNeXt`) حين يكون التعميم النهائي هو المعيار الأهم | استخدام `Adam` الكلاسيكي مع تنظيم $L_2$ مدمج داخل التدرج بدلاً من تناقص الأوزان المفصول في `AdamW` |
| **التحقق من طبقة مخصصة أو كيرنل `Autograd`** | **فحص التدرجات بالفروق المتمركزة (`Centered Difference`)** بخطوة $\varepsilon \approx 10^{-6}$ بدقة `float64` | استخدم `torch.autograd.gradcheck` عند العمل داخل `PyTorch` | استخدام الفروق الأمامية $O(\varepsilon)$ أو تشغيل `gradcheck` بدقة `float32` حيث يطغى خطأ التقريب |
| **معالجة سوء التكييف (`High Condition Number`)** | **التوحيد القياسي للميزات (`Standardization`) + `RMSNorm`/`LayerNorm` + محسّن تكيفي** | طبّق التهيئة الدقيقة (`Kaiming`/`Xavier`) مع تدرج معدل التعلم في الشبكات العميقة | رفع معدل التعلم في `SGD` فوق عتبة الاستقرار $2/\lambda_{\max}$ مما يؤدي إلى تذبذب متفجّر |
| **الهروب من نقاط السرج والهضاب المسطحة** | **الضجيج العشوائي في الدفعات الصغيرة (`Mini-Batch Noise`) + الزخم (`Momentum`)** | خفّض حجم الدفعة أو أضف `Warmup` عند استقرار التدرج قرب الصفر في بداية التدريب | الاعتماد على `Gradient Descent` الكامل دون زخم أو تهيئة متماثلة تماماً (الأوزان الصفرية) |

> **متى لا تستخدم التدرجات العددية (`Finite Differences`) في التدريب؟**
> الفروق المنتهية المتمركزة تتطلب $2d$ استدعاءً كاملاً للدالة لحساب تدرج واحد في فضاء أبعاده $d$. هي أداة **تحقق واختبار (`Unit Testing / Gradcheck`)** فقط؛ أما التدريب الفعلي فيعتمد حصراً على **التفاضل العكسي التلقائي (`Reverse-Mode Autodiff / Backpropagation`)** الذي يحسب جميع المشتقات بتكلفة مسار أمامي وخلفي واحد مستقل عن $d$.

---

## الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    FWD["المسار الأمامي: x -> z1 -> h1=tanh(z1) -> y_hat -> Loss"] --> CHAIN["قاعدة السلسلة (VJP): dL/dW2 و dL/dW1"]
    CHAIN --> CHECK["فحص التدرجات: Centered Finite-Diff (float64)"]
    CHECK --> OPT["التحديث التكراري: SGD مقابل Momentum مقابل AdamW"]
    OPT --> CONV["تشخيص رقم الشرط kappa ونقاط السرج"]
```

### 1. التدرج (`Gradient`) ومصفوفة ياكوبي (`Jacobian`) وقاعدة السلسلة (`Backpropagation`)

لدالة خسارة قياسية $\mathcal{L}: \mathbb{R}^d \to \mathbb{R}$، يشير **متجه التدرج** إلى اتجاه الصعود الأسرع، بينما يشير $-\nabla_{\mathbf{w}}\mathcal{L}$ إلى اتجاه الهبوط الأسرع محلياً:

$$\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = \begin{bmatrix} \frac{\partial \mathcal{L}}{\partial w_1} & \frac{\partial \mathcal{L}}{\partial w_2} & \dots & \frac{\partial \mathcal{L}}{\partial w_d} \end{bmatrix}^\top$$

ولتحويل متجهي $\mathbf{h} = f(\mathbf{z})$ حيث $f: \mathbb{R}^m \to \mathbb{R}^n$، تصف **مصفوفة ياكوبي (`Jacobian`)** $\mathbf{J}_f \in \mathbb{R}^{n \times m}$ جميع المشتقات الجزئية $(\mathbf{J}_f)_{ij} = \frac{\partial h_i}{\partial z_j}$. وتجمع **قاعدة السلسلة** الطبقات المتعاقبة عبر ضرب المتجه في الياكوبيان (`Vector-Jacobian Product — VJP`) دون تشكيل مصفوفات ضخمة:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(1)}} = \left(\frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(1)}}\right) \odot \left(1 - \tanh^2(\mathbf{z}^{(1)})\right), \qquad \nabla_{\mathbf{W}_1} \mathcal{L} = \mathbf{X}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(1)}} + \lambda \mathbf{W}_1$$

وللتحقق من صحة التدرج التحليلي عددياً نستخدم **الفروق المنتهية المتمركزة** ذات الخطأ التربيعي $O(\varepsilon^2)$:

$$\frac{\partial \mathcal{L}}{\partial w_i} \approx \frac{\mathcal{L}(\mathbf{w} + \varepsilon \mathbf{e}_i) - \mathcal{L}(\mathbf{w} - \varepsilon \mathbf{e}_i)}{2\varepsilon}, \qquad \text{RelErr} = \frac{\|\mathbf{g}_{\text{ana}} - \mathbf{g}_{\text{num}}\|_2}{\|\mathbf{g}_{\text{ana}}\|_2 + \|\mathbf{g}_{\text{num}}\|_2}$$

### 2. رقم الشرط (`Condition Number`) ونقاط السرج ومعادلات `SGD` و`Momentum` و`AdamW`

عند فحص مصفوفة هيس (`Hessian`) $\mathbf{H} = \nabla^2 \mathcal{L}(\mathbf{w})$ عند نقطة حرجة $\nabla\mathcal{L}(\mathbf{w}^*) = \mathbf{0}$:
- إذا كانت جميع القيم الذاتية $\lambda_i > 0$ فهي **نهاية صغرى محلية**، ويحكم **رقم الشرط** $\kappa = \lambda_{\max} / \lambda_{\min}$ سرعة تقارب `SGD` (حيث يستقر `SGD` فقط عند $\eta < 2/\lambda_{\max}$).
- إذا كانت هناك قيم ذاتية موجبة وأخرى سالبة (كما في $f(w_1, w_2) = w_1^2 - w_2^2$ حيث $\lambda_1 = +2$ و$\lambda_2 = -2$) فهي **نقطة سرج (`Saddle Point`)** وليست نهاية صغرى!

وللتغلب على التعرّج في الأودية ذات $\kappa \gg 1$ ننتقل من `SGD` إلى `Momentum` ثم إلى **`AdamW`** بتناقص الأوزان المفصول:

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)(\mathbf{g}_t \odot \mathbf{g}_t)$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \qquad \mathbf{w}_t = (1 - \eta \lambda)\mathbf{w}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}$$

---

## أعطال التحسين والتدرجات الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الرياضي أو التدريبي الشائع | الأثر التشغيلي على التدريب | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انفجار الخسارة إلى `NaN` في الخطوات الأولى** | توقف التدريب فوراً أو تذبذب عنيف للخسارة | معدل تعلم $\eta > 2/\lambda_{\max}$ في اتجاه انحناء حاد أو غياب `Gradient Clipping` | تخفيض $\eta$، إضافة `Linear Warmup`، وتطبيق تقليم التدرجات (`clip_grad_norm_`) |
| **2. تذبذب `SGD` عبر جدران الوادي وتباطؤ التقارب** | بطء شديد في انخفاض الخسارة رغم صغر القيم | ارتفاع رقم الشرط $\kappa = \lambda_{\max}/\lambda_{\min}$ لعدم تطبيع الميزات أو تباين المقاييس | توحيد قياس المدخلات واستخدام `Momentum` أو `AdamW` لمعايرة الخطوة لكل محور |
| **3. فشل `gradcheck` بخطأ نسبي كبير (`> 1e-4`)** | أخطاء صامتة في أوزان طبقة مخصصة وتدهور الدقة | نسيان مشتقة دالة التنشيط أو القسمة على حجم الدفعة $N$ أو إشارة خاطئة | فحص كل خطوة في `VJP` ومقارنتها بالفروق المتمركزة عند $\varepsilon = 10^{-6}$ بدقة `float64` |
| **4. خلط تنظيم $L_2$ داخل تدرج `Adam`** | ضعف فعالية التنظيم وتبعيتها لحجم التدرج التاريخي $\sqrt{\hat{\mathbf{v}}_t}$ | إضافة $\lambda \mathbf{w}$ إلى $\mathbf{g}_t$ قبل القسمة على $\sqrt{\hat{\mathbf{v}}_t}$ | الانتقال إلى **`AdamW`** الذي يطبّق $(1 - \eta \lambda)\mathbf{w}_{t-1}$ بشكل مفصول عن التحديث التكيفي |
| **5. خطأ إلغاء الفاصلة العائمة (`Cancellation`) في `gradcheck`** | ارتفاع الخطأ العددي عند تصغير $\varepsilon$ إلى $10^{-13}$ | طرح عددين متقاربين جداً في تمثيل `IEEE-754 float64` يفقد الخانات المعنوية | تثبيت $\varepsilon \in [10^{-7}, 10^{-5}]$ في الفروق المتمركزة وعدم النزول قرب دقة الآلة $\epsilon_{\text{mach}}$ |
| **6. تجمّد التدريب قرب نقطة سرج أو تهيئة متماثلة** | بقاء التدرج قرب الصفر وثبات الخسارة دون تحسّن | انعدام التدرج عند نقطة سرج أو تهيئة جميع الأوزان بالقيمة نفسها | التهيئة العشوائية المنضبطة (`Xavier`/`He`) مع زخم ودفعات عشوائية (`Mini-Batch`) |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **رسوم `Matplotlib` المدمجة فعلياً داخل الدفتر**: لوحة **مسارات `SGD` مقابل `Momentum` مقابل `AdamW` على خطوط الكنتور ومنحنى التقارب اللوغاريتمي**، ولوحة **حقل التدرجات حول نقطة السرج ومنحنى التوازن بين خطأ البتر وخطأ التقريب في `gradcheck`**، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/optimization_lab.py --out /tmp/sdc_opt.png
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_calculus_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **المشتقات والياكوبيان والتحسين (35 دقيقة):** قاعدة السلسلة، فحص التدرجات، رقم الشرط $\kappa$، نقاط السرج، و`AdamW`.
2. **التطبيق البصري في الدفتر (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص مسارات الكنتور ومنحنى خطأ $\varepsilon$، وتجربة تغيير $\kappa$ ومعدل التعلم $\eta$.
3. **إكمال تحدي المتعلّم `# TODO` (35 دقيقة):** بناء دالة التدرج التحليلي والانتشار الخلفي للانحدار اللوجستي المنظّم (`logistic_loss_and_grad`) والتحقق منه عبر `gradcheck` وتدريبه باستخدام `AdamW`.
4. **بوابة إثبات البناء و`--out` (35 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_calculus_checkpoint.py`](tests/test_calculus_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Dive into Deep Learning — Calculus & Gradients](https://d2l.ai/chapter_preliminaries/calculus.html) — مدخل هندسي واضح للمشتقات الجزئية والتدرجات وقاعدة السلسلة بأكواد عملية.
- [Dive into Deep Learning — Optimization Algorithms](https://d2l.ai/chapter_optimization/index.html) — مقارنة معمّقة بين `SGD` و`Momentum` و`RMSProp` و`Adam` وجدولة معدل التعلم.
- [The Matrix Calculus You Need For Deep Learning (Parr & Howard)](https://explained.ai/matrix-calculus/) — أشهر مرجع عملي مفتوح لاشتقاق تدرجات المصفوفات والانتشار الخلفي دون غموض.
- [Stanford CS231n — Optimization & Gradient Checks](https://cs231n.github.io/optimization-1/) — دليل عملي متقن لفحص التدرجات بالفروق المتمركزة وتصحيح أخطاء الانتشار الخلفي.
- [Stanford CS231n — Parameter Updates (Momentum & Adam)](https://cs231n.github.io/neural-networks-3/) — تحليل سلوك المحسّنات الحديثة وتأثير رقم الشرط وتناقص الأوزان.
- [3Blue1Brown — Calculus Interactive Lessons](https://www.3blue1brown.com/topics/calculus) — شروحات بصرية مركّزة لبناء حدس الاشتقاق وقاعدة السلسلة.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Essence of Calculus (قائمة تشغيل، 12 محاضرة)](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) *(EN — الحدس البصري الجوهري للتفاضل ومعدلات التغير وقاعدة السلسلة)*.
- [3Blue1Brown — Gradient Descent, How Neural Networks Learn (Ch. 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) *(EN — كيف يتحرك الهبوط بالتدرج عبر سطح الخسارة لتقليل الخطأ)*.
- [3Blue1Brown — Backpropagation Calculus (Ch. 4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) *(EN — الاشتقاق الدقيق لقاعدة السلسلة داخل الانتشار الخلفي للشبكات العصبية)*.

[الوحدة السابقة: الجبر الخطي للذكاء الاصطناعي](../11-linear-algebra-for-ai/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: الاحتمالات والإحصاء ونظرية المعلومات](../13-probability-statistics-and-info-theory/README.md)
