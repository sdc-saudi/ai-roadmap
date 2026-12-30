[المحطة السابقة: أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md)

---

# المحطة 03 — `Losses and optimizers` | دوال الخسارة والمحسّنات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/03-losses-and-optimizers/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` اشتقاق `LogSumExp` و`IEEE-754` ومعادلة `AdamW` المفصولة + `45 د` مختبر استقرار الخسارة وتفريق `AdamW` عن `Adam+L2` وتدريب `MLP` بجدولة `Warmup+Cosine` + `30 د` تحدي المتعلّم `# TODO` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 02 — أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/losses_and_optimizers.py`](examples/losses_and_optimizers.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_losses_optimizers_checkpoint.py`](tests/test_losses_optimizers_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنهار أنظمة التدريب الحقيقية من خطأين صامتين في قلب دالة الخسارة والمحسّن: الأول هو حساب `log(softmax(logits))` أو `log(sigmoid(logits))` بشكل ساذج حيث يفيض `exp(100)` إلى `inf` في دقة `float32` أو يختفي `1 - sigmoid(100)` إلى `0.0`، وعندها لا يعطي معيار **`IEEE-754`** القيمة `NaN` من `log(0)` كما يُشاع خطأً بل يعطي **`log(0) = -inf`**، ثم ينفجر ناتج **`0 * (-inf) = NaN`** داخل حد الخسارة الثنائية! والخطأ الثاني هو الخلط بين تنظيم `L2` المدمج داخل `Adam` وبين اضمحلال الوزن المفصول في **`AdamW`**، إذ يضعف تأثير `L2` في `Adam` على الأوزان ذات التدرجات الكبيرة لأنها تُقسم على الجذر التربيعي للعزم الثاني $\sqrt{\hat{v}_t}$.

تنتقل هذه المحطة من الدوال التعليمية البسيطة إلى مختبر `PyTorch` إنتاجي يثبت ثلاث ركائز عملياً:
- **إثبات الاستقرار العددي (`LogSumExp`):** مقارنة فشل `torch.log(torch.softmax(z))` و`sigmoid + log` عند `logits` بحجم `+/- 100` أمام دقة `F.cross_entropy` و`F.binary_cross_entropy_with_logits` وتطابقهما مع اشتقاقنا اليدوي إلى أقل من `1e-5`.
- **الإثبات العددي لتمايز `AdamW` عن `Adam + L2`:** اختبار متجه أوزان بتدرجات متباينة (`1e-3` مقابل `1.0`) لإثبات التباعد الرياضي وتطابق خطوة `PyTorch` مع المعادلة التحليلية المغلقة بدقة `< 1e-12`.
- **مقارنة محسّنات `PyTorch` مع الجدولة والقص:** تدريب شبكة `CompactBenchmarkMLP` على بيانات حلزونية غير متناظرة المقياس للمقارنة بين `SGD(momentum=0.9)` و`Adam` و`AdamW` مع جدولة **الإحماء الخطي + التخميد الجيبي** (`SequentialLR([LinearLR, CosineAnnealingLR])`) وقص معيار التدرج العالمي (`clip_grad_norm_`) وتتبع معايير التدرج لكل طبقة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **دالة خسارة التصنيف** | **`F.cross_entropy` للتصنيف متعدد الفئات و`F.binary_cross_entropy_with_logits` للثنائي** | أضف `label_smoothing=0.05` عند فرط الثقة أو `pos_weight` عند عدم توازن الفئات | تمرير مخرجات `softmax` أو `sigmoid` إلى دالة خسارة تقبل `logits` أو حساب `log(softmax)` يدوياً |
| **المحسّن الافتراضي للنماذج الحديثة** | **`torch.optim.AdamW` بمعدل تعلّم `3e-4` إلى `1e-3` و`weight_decay=1e-2`** | استخدم `SGD+Momentum` في بعض الشبكات الالتفافية أو `Muon` لمصفوفات النماذج اللغوية | تمرير `weight_decay > 0` إلى `torch.optim.Adam` الكلاسيكي وتوقع سلوك اضمحلال وزن مفصول |
| **جدولة معدل التعلّم (`LR Schedule`)** | **إحماء خطي (`5%–10%` من الخطوات) يتبعه تخميد جيبي (`SequentialLR`)** | استخدم `WSD` (`Warmup-Stable-Decay`) في التدريب المسبق الطويل متعدد المراحل | الإبقاء على معدل تعلّم ثابت مرتفع حتى نهاية التدريب دون إحماء أو تخميد |
| **حماية استقرار التدرجات** | **`torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` مع تسجيل المعيار قبل القص** | ارفع `max_norm` إلى `2.0` في شبكات `MLP` الصغيرة المستقرة فقط | إخفاء انفجار التدرجات بقص صامت دون مراقبة `grad_norm` قبل القص عبر الطبقات |

> **متى تفضل `SGD+Momentum` أو `Muon` على `AdamW`؟**
> يظل **`AdamW`** هو نقطة البداية الأسرع والأكثر أماناً للشبكات اللغوية والمحولات والتدريب التكيفي لأن تطبيعه لكل معامل يعالج تباين مقاييس التدرجات تلقائياً. لكن في **الشبكات الالتفافية البصرية (`ResNet / ConvNeXt` الصغيرة)** عند وجود ميزانية ضبط كافية، يحقق **`SGD(momentum=0.9)`** مع `CosineAnnealingLR` أحياناً تعميماً أعلى واستهلاكاً أقل بنصف ذاكرة حالة المحسّن (`1` حالة لكل وزن بدلاً من `2`). أما في تدريب **مصفوفات الأوزان ثنائية الأبعاد داخل نماذج `Transformer` الحديثة (`2025–2026`)** فقد برز محسّن **`Muon`** (المبني على تعامد زخم التحديث عبر تكرارات `Newton-Schulz`) لتسريع التقارب وتقليل تكلفة `FLOPs` لمصفوفات الطبقات المخفية، بينما يُبقى `AdamW` لطبقات التضمين والرأس الإخراجي والمعاملات أحادية البعد (`1D`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    LOG["Raw Logits z"] --> LSE["LogSumExp Max-Shift<br/>m = max(z)"]
    LSE --> CE["F.cross_entropy / BCEWithLogits<br/>خسارة منتهية ودقيقة"]
    CE --> CLIP["backward() + clip_grad_norm_<br/>تتبع معيار التدرج لكل طبقة"]
    CLIP --> SCHED["SequentialLR<br/>LinearLR Warmup -> CosineAnnealingLR"]
    SCHED --> OPT["AdamW Decoupled Decay<br/>مقارنة ضد SGD+Momentum وAdam"]
```

### 1. حيلة `LogSumExp` ومعيار `IEEE-754` الدقيق

لطرح القيمة العظمى $m = \max_k z_k$ أثر صفري رياضياً على القيمة لكنه يمنع طفح `exp(z)` نحو `+\infty` واختفاء المقام نحو `0`:

$$\log \sum_{k=1}^{C} e^{z_k} = m + \log \sum_{k=1}^{C} e^{z_k - m}, \qquad \mathcal{L}_{\text{CE}}(z, y) = -z_y + m + \log \sum_{k=1}^{C} e^{z_k - m}$$

وبالمثل في التصنيف الثنائي تُكتب الصيغة المستقرة على قيم `logits` الخام مباشرة دون `sigmoid`:

$$\mathcal{L}_{\text{BCE}}(z, y) = \max(z, 0) - z \cdot y + \log\!\left(1 + e^{-|z|}\right)$$

وتنبيه دقيق وفق معيار **`IEEE-754`**: ناتج $\log(0) = -\infty$ (وليس `NaN` كما يخلط البعض)، لكن في صيغة الخسارة الثنائية الساذجة $-[y\log p + (1-y)\log(1-p)]$ عندما تكون $y=1$ و$p=\sigma(100)=1.0$ في `float32` فإن الحد الثاني يصبح $0 \cdot \log(0) = 0 \cdot (-\infty) = \text{NaN}$ فيُفسد الخسارة والتدرج بالكامل!

### 2. اضمحلال الوزن المفصول في `AdamW` مقابل `Adam + L2`

في **`AdamW`** ينفصل الانكماش المباشر للأوزان $(1 - \eta\lambda)\theta_t$ عن التدرج التكيفي المقسوم على $\sqrt{\hat{v}_t}$:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_{t+1} = (1 - \eta \lambda)\,\theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

أما في **`Adam + L2`** فيُضاف الحد $\lambda\theta_t$ إلى التدرج $g_t^{\text{L2}} = g_t + \lambda\theta_t$ قبل تحديث $m_t$ و$v_t$، مما يجعل معامل الانكماش الفعلي يتقلّص عكسياً مع $\sqrt{\hat{v}_t}$ ويفقد اتساقه عبر الأوزان ذات التدرجات المتباينة.

---

## 3. أعطال الخسارة والتحسين الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. `NaN` فوري في الخسارة الثنائية أو متعددة الفئات** | `loss = nan` مع أن الأوزان سليمة | حساب `log(softmax(z))` أو `log(1 - sigmoid(z))` فينتج `exp(100)=inf` أو `0 * (-inf) = NaN` | استخدام `F.cross_entropy` و`F.binary_cross_entropy_with_logits` على `logits` الخام حصراً |
| **2. ضعف التنظيم مع `Adam(weight_decay=...)`** | فرط تخصيص مستمر رغم رفع `weight_decay` | دمج عقوبة `L2` داخل المقام التكيفي $\sqrt{\hat{v}_t}$ | التحول إلى `torch.optim.AdamW` وفصل `bias` وطبقات التطبيع عن `weight_decay` عند التوسع |
| **3. قفزات حادة في بداية التدريب** | ارتفاع مفاجئ للخسارة خلال الحقب الأولى | معدل تعلّم كبير قبل استقرار العزم الثاني `v_t` | تفعيل إحماء خطي عبر `SequentialLR([LinearLR, CosineAnnealingLR])` |
| **4. انفجار تدرجات صامت في الطبقات العميقة** | تقلب حاد في الدقة أو انحراف التحديثات | غياب قص التدرج أو عدم تسجيل معيار التدرج قبل القص | استدعاء `clip_grad_norm_(model.parameters(), max_norm=1.0)` ومراقبة معيار كل طبقة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)** لمنحنى جدولة `Warmup+Cosine` وخسارة `SGD+Momentum` مقابل `Adam` و`AdamW` ومسار معايير التدرج عبر الطبقات، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/losses_and_optimizers.py --out /tmp/sdc_t03_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_losses_optimizers_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — torch.optim](https://docs.pytorch.org/docs/stable/optim.html) — الدليل الرسمي للمحسّنات (`SGD` و`Adam` و`AdamW`) وجدولات معدل التعلّم.
- [PyTorch Documentation — torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) — الصياغة الرسمية لاضمحلال الوزن المفصول ومعاملات `AdamW`.
- [PyTorch Documentation — torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) — المرجع الرسمي لخسارة الانتروبيا المتقاطعة المستقرة عبر `LogSoftmax`.
- [PyTorch Documentation — SequentialLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.SequentialLR.html) — تركيب جدولة الإحماء الخطي والتخميد الجيبي في `PyTorch`.
- [Loshchilov & Hutter — Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) — الورقة التأسيسية التي أثبتت تفوق اضمحلال الوزن المفصول في `AdamW` على `Adam + L2`.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Gradient Descent (Ch. 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) *(EN — كيف تهبط خوارزمية التحسين على سطح دالة الخسارة نحو القاع)*.
- [StatQuest — Entropy for Data Science](https://www.youtube.com/watch?v=YtebGVx-Fxw) *(EN — الحدس الإحصائي لدالة الإنتروبيا والانتروبيا المتقاطعة `Cross-Entropy`)*.
- [3Blue1Brown — Essence of Calculus (قائمة تشغيل، 12 محاضرة)](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) *(EN — الأساس الرياضي للاشتقاق والتدرجات والتحسين في التعلّم العميق)*.

---

[المحطة السابقة: أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md)
