[المحطة السابقة: التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: محاذاة ما بعد التدريب والتقطير](../14b-post-training-alignment-and-distillation/README.md)

---

# المحطة 14 — `Fine-tuning Strategies` | استراتيجيات الضبط الدقيق الفعّال (`LoRA` و`DoRA` و`QLoRA`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/14-fine-tuning-strategies/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` معادلات `LoRA` و`DoRA` وذاكرة `QLoRA NF4 + AdamW` + `45 د` بناء `LoRALinear` و`DoRALinear` والتحقق من دمج الأوزان `< 1e-5` + `50 د` مقارنة `Full-FT` و`LoRA` و`DoRA` وحفظ محوّل `SafeTensors` وإتمام `# TODO` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 13 — التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/lora_adapter_finetune.py`](examples/lora_adapter_finetune.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_peft_lora_dora_checkpoint.py`](tests/test_peft_lora_dora_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يتطلب **الضبط الدقيق الكامل (`Full Fine-Tuning`)** لنموذج يحوي `7B` معاملاً بدقة `BF16` مع محسن `AdamW` نحو `104.3 GiB` من ذاكرة `VRAM` للحالات وحدها (قبل التفعيلات)، فضلاً عن الحاجة إلى تخزين نسخة كاملة (`14 GB`) لكل عميل أو مهمة متخصصة. تعالج تقنيات **الضبط الفعّال للمعاملات (`PEFT`)** هذه المعضلة بتجميد أوزان الشبكة الأساسية (`Base Weights`) وتدريب محوّلات منخفضة الرتبة (`Low-Rank Adapters`) لا تتجاوز `0.5%–1.5%` من المعاملات مع قابلية الدمج الكامل وقت الاستدلال دون أي كلفة زمنية إضافية.

تركّز هذه المحطة على **الميكانيكا الداخلية لتقنيات `PEFT` داخل `PyTorch`** (بفارق واضح عن المعالجة التطبيقية عالية المستوى للنماذج اللغوية في المسار `04`)، عبر أربعة إثباتات برمجية ورياضية حقيقية:
- **طبقة `LoRALinear(nn.Module)` الكاملة:** تجميد $W_0$ تماماً (`requires_grad=False`) وتهيئة $A$ بتوزيع `Kaiming Uniform` و$B$ بالأصفار لإثبات تطابق تام عند الخطوة صفر (`max_diff == 0.0`)، ثم تنفيذ الدمج الصفري الكلفة $W' = W_0 + \frac{\alpha}{r}BA$ والتحقق العددي الصارم (`< 1e-5`).
- **طبقة `DoRALinear(nn.Module)` (التحليل القائم على المقدار والاتجاه):** فصل متجه المقدار القابل للتعلّم $m$ عن التحديث الاتجاهي منخفض الرتبة عبر $W' = m \odot \frac{W_0 + \frac{\alpha}{r}BA}{\|W_0 + \frac{\alpha}{r}BA\|_c}$ لمحاكاة ديناميكية الضبط الكامل بدقة أعلى عند الرتب المنخفضة.
- **المحاسبة الدقيقة لذاكرة `QLoRA` (`4-bit NF4`) وحالات `AdamW`:** مقارنة الذاكرة الفعلية لنموذج `7B` بين الضبط الكامل (`104.3 GiB`) و`LoRA/DoRA` (`~13.7 GiB`) و`QLoRA NF4` (`~4.2 GiB`؛ توفير يفوق `95%` يفتح باب التدريب على بطاقة `T4 / 16 GB`).
- **حفظ المحوّل فقط بصيغة `SafeTensors`:** تخزين موترات المحوّل القابلة للتدريب فقط (`lora_A` و`lora_B`) مع بصمة `SHA-256` وإعادة تحميلها فوق الشبكة الأساسية المجمدة مع إثبات تطابق صفري الخطأ (`0.0`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **ضبط نموذج متوسط/كبير على مهمة متخصصة مع ذاكرة متاحة** | **`LoRA` أو `DoRA` (`r = 16`, `alpha = 32`) على جميع الإسقاطات الخطية (`q/k/v/o/gate/up/down`)** | استخدم **`DoRA`** عندما تكون الرتبة منخفضة (`r = 4..8`) وتحتاج سلوكاً أقرب للضبط الكامل | حصر `LoRA` على `q_proj` و`v_proj` فقط في المهام المعقدة أو نسيان دمج الأوزان قبل النشر |
| **التدريب على بطاقة واحدة محدودة الذاكرة (`16–24 GB VRAM`)** | **`QLoRA` (`4-bit NF4` مزدوج التكميم للأوزان المجمدة + محوّلات `BF16` + `Paged AdamW`)** | ارفع إلى `BF16 LoRA` متى اتسعت الذاكرة لتجنب كلفة فك التكميم اللحظي (`Dequantization Overhead`) | محاولة `Full Fine-Tuning` لنموذج `7B` على بطاقة `24 GB` أو استخدام `pickle` لحفظ المحوّلات |
| **خدمة عشرات المهام المتخصصة من نموذج أساسي واحد** | **تخزين محوّلات `SafeTensors` منفصلة (`< 100 MB` لكل مهمة) وتبديلها ديناميكياً (`Multi-LoRA`)** | ادمج الأوزان (`merge_weights`) في ملف `SafeTensors` واحد إذا كان لديك مهمة وحيدة بزمن استجابة حرج | حفظ نسخة نموذج كاملة (`14 GB`) لكل عميل أو لكل تجربة ضبط دقيق |

> **متى تحتاج `Full Fine-Tuning` بدلاً من `LoRA`؟**
> 1. **عند حقن معرفة مجالية ضخمة أو لغة جديدة لم ترد في التدريب المسبق:** سعة التحديث منخفض الرتبة ($r \ll d$) ممتازة لتعديل الأسلوب والتخصص السلوكي، لكن استيعاب مليارات الرموز من لغة جديدة أو معجم طبي/علمي كامل يتطلب سعة التمثيل الكاملة لجميع الأوزان.
> 2. **النماذج الصغيرة (`< 500M` معامل) حيث الذاكرة ليست عنق زجاجة:** عندما يتسع النموذج وحالات `AdamW` بسهولة على بطاقة واحدة، يكون الضبط الكامل أسرع تقارباً وأبسط صيانة دون حاجة إلى ضبط `r` و`alpha`.
> 3. **تغيير المعمارية الجوهري أو إضافة وسائط إدخال جديدة تماماً (`New Modality Alignment`):** عند تدريب مُسقِط بصري أو صوتي جديد مع تكييف عميق للمُشفّر الأساسي، غالباً ما يتفوق الضبط الكامل أو فك التجميد المرحلي على محوّلات الرتبة المنخفضة وحدها.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["Input Tensor x"] --> W0["Frozen Base Weight W_0<br/>(BF16 or 4-bit NF4 · 0 Grad)"]
    X --> A["Trainable A (r x d_in)<br/>Kaiming Uniform Init"]
    A --> B["Trainable B (d_out x r)<br/>Zero Init (Step-0 Delta = 0)"]
    B --> SC["Scale (alpha / r) * B A"]
    W0 --> DORA{"PEFT Mode"}
    SC --> DORA
    DORA -- "LoRA" --> LOUT["W' = W_0 + (alpha/r) B A"]
    DORA -- "DoRA" --> DOUT["W' = m * (W_0 + (alpha/r) B A) / ||·||_c"]
    LOUT --> MERGE["Zero-Latency Merge + SafeTensors Adapter"]
    DOUT --> MERGE
```

### 1. معادلة `LoRA` والتهيئة الصفرية والدمج الصفري الكلفة

في طبقة خطية أبعادها $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$، يحصر `LoRA` التحديث في فضاء جزئي رتبته $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$h = W_0 x + \frac{\alpha}{r}\, B A x, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}} \sim \text{Kaiming}, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r} = \mathbf{0}$$

تضمن تهيئة $B = \mathbf{0}$ أن يكون $\Delta W = \frac{\alpha}{r}BA = \mathbf{0}$ عند الخطوة صفر، بينما تمنع التهيئة العشوائية للمصفوفة $A$ انعدام التدرجات العائدة إلى $B$ ($\nabla_B \mathcal{L} \propto \frac{\alpha}{r} g (Ax)^\top \neq \mathbf{0}$). وبعد انتهاء التدريب يُدمج المحوّل نهائياً في مصفوفة واحدة دون أي عملية إضافية وقت الاستدلال:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r}\, B A, \qquad \text{Trainable Ratio} = \frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}}\cdot d_{\text{out}}}$$

### 2. التحليل القائم على المقدار والاتجاه في `DoRA`

يُظهر تحليل التحديثات في الضبط الكامل أن الشبكة تُعدّل **مقدار (`Magnitude`)** كل صف أوزان واتجاهه (`Direction`) بصورة شبه مستقلة، بينما يربط `LoRA` بينهما خطياً. يفصل **`DoRA`** (`Weight-Decomposed Low-Rank Adaptation`) المقدار $m \in \mathbb{R}^{d_{\text{out}} \times 1}$ (المهيأ إلى $\|W_0\|_c$) عن التحديث الاتجاهي منخفض الرتبة:

$$W' = m \odot \frac{W_0 + \frac{\alpha}{r}\, B A}{\left\|W_0 + \frac{\alpha}{r}\, B A\right\|_c}$$

حيث $\|\cdot\|_c$ هو المعيار الإقليدي لكل صف (لكل قناة إخراج)، وعند الخطوة صفر ($B = \mathbf{0}$ و$m = \|W_0\|_c$) تعود المعادلة حرفياً إلى $W' = W_0$، كما يمكن دمج $W'$ بعد التدريب في طبقة `nn.Linear` قياسية بالكلفة الصفرية نفسها.

### 3. المحاسبة الدقيقة لذاكرة `VRAM` في `Full-FT` مقابل `LoRA` مقابل `QLoRA`

لنموذج يحوي $\Psi$ معاملاً مع نسبة معاملات محوّل قابلة للتدريب $\rho \in (0, 1]$ (نحو $\rho \approx 0.006$ عند $r=16$ لجميع الإسقاطات الخطية) وحالات محسن `AdamW` (`12` بايت لكل معامل قابل للتدريب + `2` بايت للتدرج + `2` بايت لأوزان المحوّل = `16` بايت لكل معامل متدرّب):

$$\text{VRAM}_{\text{Full-FT}} = 16\Psi, \qquad \text{VRAM}_{\text{LoRA (BF16)}} = 2\Psi + 16\rho\Psi, \qquad \text{VRAM}_{\text{QLoRA (NF4)}} \approx 0.55\Psi + 16\rho\Psi$$

لنموذج `7B` معامل ($\Psi = 7\times 10^9$): تنخفض ذاكرة الحالات من **`104.31 GiB`** في الضبط الكامل إلى **`13.66 GiB`** في `LoRA BF16` (توفير `86.9%`)، ثم إلى **`4.21 GiB`** فقط في `QLoRA NF4` (توفير `96.0%`).

---

## 3. أعطال الضبط الدقيق الفعّال ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تهيئة كل من `A` و`B` بالأصفار** | ثبات الخسارة تماماً عند قيمتها الابتدائية وتدرجات صفرية للمصفوفتين `A` و`B` | $\nabla_B \mathcal{L} \propto Ax = 0$ و$\nabla_A \mathcal{L} \propto B^\top g = 0$ | تهيئة `A` عشوائياً (`Kaiming`) وتصفير `B` وحدها فقط |
| **2. استخدام معدل تعلّم `Full-FT` الصغير مع `LoRA`** | بطء شديد في تقارب المحوّل وتفوّق واضح للضبط الكامل | المحوّل منخفض الرتبة يبدأ من الصفر ويحتاج خطوة أكبر من تحديث كل الأوزان | رفع معدل تعلّم `LoRA / DoRA` بنحو `3x–10x` مقارنة بمعدل الضبط الكامل مع إحماء خطي |
| **3. نسيان دمج `alpha / r` أو خطأ تطبيع `DoRA` عند الدمج** | تطابق دقة التدريب وانهيار الدقة بعد تصدير النموذج المدمج | جمع `W0 + B @ A` دون عامل `alpha / r` أو تجاهل قسمة المعيار في `DoRA` | اختبار `max_abs_diff < 1e-5` بين خرج النموذج المغلّف والمُدمج على دفعة تحقق قبل النشر |
| **4. حفظ `state_dict()` الكامل بدلاً من المحوّل فقط** | تضخم ملف المحوّل إلى عشرات الجيجابايت وفقدان ميزة `PEFT` | استدعاء `save_file(model.state_dict())` يشمل الأوزان المجمدة `W_0` | تصفية التصدير على المعاملات التي تحقق `param.requires_grad` فقط مع توثيق `SHA-256` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنيات خسارة التكيّف (`Full-FT` مقابل `LoRA` مقابل `DoRA`)، ومقارنة الدقة مقابل نسبة المعاملات المدرّبة، وتفصيل ذاكرة `7B` بين الضبط الكامل و`LoRA` و`DoRA` و`QLoRA`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/lora_adapter_finetune.py --out /tmp/sdc_t03_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_peft_lora_dora_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hu et al. — LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — الورقة البحثية الأصلية التي قدّمت محوّلات `LoRA` والتهيئة الصفرية والدمج الصفري الكلفة.
- [Dettmers et al. — QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — تكميم `4-bit NormalFloat (NF4)` والتكميم المزدوج ومحسنات الذاكرة المصفّحة.
- [Liu et al. — DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — فصل المقدار عن الاتجاه في محوّلات الرتبة المنخفضة لسد الفجوة مع الضبط الكامل.
- [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) — الدليل المفاهيمي التطبيقي لآليات `LoRA` و`DoRA` ومعاملات الرتبة والتحجيم.
- [Hugging Face — PEFT Documentation](https://huggingface.co/docs/peft/index) — المرجع العملي الشامل لمكتبة `PEFT` ودمج المحوّلات وتخزينها بصيغة `SafeTensors`.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — LoRA: Low-Rank Adaptation of Large Language Models (Math & PyTorch from Scratch)](https://www.youtube.com/watch?v=PXWYUTMt-AU) *(EN — اشتقاق وبناء طبقة `LoRA` من الصفر في `PyTorch` والتحقق من الدمج)*.
- [Coursesteach — LoRA Fine-Tuning Explained for LLMs](https://www.youtube.com/watch?v=weBjuvpvY7A) *(EN — شرح وتطبيق التكيّف منخفض الرتبة `LoRA` للنماذج الكبيرة)*.
- [IBM Technology — RAG vs Fine-Tuning vs Prompt Engineering](https://www.youtube.com/watch?v=zYGDpG-pTho) *(EN — إطار اتخاذ القرار بين الضبط الدقيق والاسترجاع وهندسة الأوامر)*.

---

[المحطة السابقة: التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: محاذاة ما بعد التدريب والتقطير](../14b-post-training-alignment-and-distillation/README.md)
