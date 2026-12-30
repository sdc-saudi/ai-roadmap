[المحطة السابقة: تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استراتيجيات الضبط الدقيق](../14-fine-tuning-strategies/README.md)

---

# المحطة 13 — `Distributed and Mixed Precision Training` | التدريب الموزع والدقة المختلطة (`AMP/BF16` و`DDP` و`FSDP2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/13-distributed-and-mixed-precision-training/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` حدود `IEEE-754` ومعادلات تراكم التدرجات وذاكرة `DDP/ZeRO/FSDP2` + `45 د` تدقيق `torch.finfo` وتشغيل `torch.amp.autocast(BF16)` وآلة `GradScaler` + `50 د` إثبات تكافؤ تراكم التدرجات وفشل `BatchNorm` وإتمام `# TODO` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 12 — تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mixed_precision_ddp_sim.py`](examples/mixed_precision_ddp_sim.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_distributed_amp_checkpoint.py`](tests/test_distributed_amp_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تُعدّ **ذاكرة البطاقة (`VRAM`)** و**عرض النطاق الترددي للحساب (`Compute Throughput`)** العائقين الأولين عند تدريب النماذج العميقة الحديثة. تتيح **الدقة المختلطة التلقائية (`Automatic Mixed Precision — AMP`)** خفض استهلاك ذاكرة التفعيلات إلى النصف ومضاعفة سرعة أنوية الموترات (`Tensor Cores`)، بينما يحل **تراكم التدرجات (`Gradient Accumulation`)** و**التدريب الموزع (`DDP` و`ZeRO` و`FSDP2`)** معضلة الدفعات الضخمة والنماذج التي تتجاوز سعة بطاقة واحدة.

ينفّذ هذا المختبر في `PyTorch` أربعة إثباتات رقمية وهندسية حقيقية دون أي محاكاة تقريبية مضللة:
- **تدقيق حدود `IEEE-754` الحقيقي عبر `torch.finfo` وموترات `float16` مقابل `bfloat16`:** التمييز الدقيق بين **أصغر عدد عادي (`Smallest Normal`)** في `FP16` وهو $2^{-14} \approx 6.1035 \times 10^{-5}$ وبين **أصغر عدد دون العادي (`Smallest Subnormal`)** وهو $2^{-24} \approx 5.9605 \times 10^{-8}$ (حيث يصفّر التمثيل إلى `0.0` فقط دون $2^{-25} \approx 2.98 \times 10^{-8}$)، في مقابل احتفاظ `bfloat16` بالنطاق الأسي الكامل لصيغة `FP32` ($\sim 1.18 \times 10^{-38}$ إلى $3.39 \times 10^{38}$).
- **تشغيل `torch.amp.autocast(dtype=torch.bfloat16)` الفعلي وآلة `GradScaler` الحتمية:** التحقق من بقاء الأوزان الرئيسة بصيغة `float32` بينما تُحسب المخرجات بصيغة `bfloat16`، وإثبات إنقاذ تدرجات `FP16` المصفرّة دون $2^{-25}$ عبر تحجيم `scale = 65536` ثم كشف الطفح (`inf`) وتخطي الخطوة وتخفيض العامل بمعامل `0.5`.
- **التكافؤ التام لتراكم التدرجات (`Gradient Accumulation`) ومصيدة `BatchNorm`:** إثبات تطابق تراكم $K = 4$ دفعات مجهرية مع `loss / K` مقابل الدفعة الكاملة بدقة `< 1e-5` على شبكة `LayerNorm`، مع فضح خطأ نسيان `/ K` (تضخم التدرجات بمقدار `4.0x` بالضبط!) وإثبات انكسار هذا التكافؤ على طبقة `BatchNorm1d`.
- **محلّل الذاكرة والاتصال الدقيق لأنماط `DDP` مقابل `ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP2)`:** حساب الذاكرة الدقيقة لكل بطاقة ($16\Psi$ في `DDP` مقابل التقسيم على $N$ بطاقة في `FSDP2`) وحجم اتصال `Ring All-Reduce` البالغ $2\frac{N-1}{N}\Psi$ عنصراً.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **الدقة المختلطة على عتاد حديث (`Ampere / Hopper / Blackwell`)** | **`BF16` عبر `torch.amp.autocast(dtype=torch.bfloat16)` دون الحاجة إلى `GradScaler`** | استخدم **`FP16 + GradScaler`** فقط على بطاقات قديمة لا تدعم `BF16` عتادياً مثل `T4` و`V100` | تشغيل `FP16` بدون `GradScaler` أو خلط `BF16` على عتاد `T4` ببطء محاكاة برمجية |
| **التدريب الموزع للنماذج التي تسع بطاقة واحدة (`<= 2B` تقريباً)** | **`DDP` (`DistributedDataParallel`) + `BF16` + `torch.compile`** | انتقل إلى **`FSDP2` (`fully_shard`)** فور ضيق ذاكرة البطاقة بحالات المحسن أو التفعيلات | استخدام `nn.DataParallel` القديم أحادي العملية (`GIL Bottleneck`) في أي مشروع حديث |
| **تدريب النماذج الكبيرة متعددة المليارات (`7B+`)** | **`FSDP2` (`ZeRO-3` الأصيل في `PyTorch`) + `Activation Checkpointing`** | أضف `Tensor / Context Parallelism` فقط عند تجاوز طبقة واحدة ذاكرة البطاقة أو مع سياقات `128K+` | تكرار حالات `AdamW` الكاملة ($12\Psi$) على كل بطاقة عبر `DDP` لعتاد `80 GB` |

> **متى لا تحتاج تدريباً موزعاً (`Multi-GPU`) أصلاً؟**
> 1. **عندما يتسع النموذج والدفعة على بطاقة واحدة مع `BF16` و`Gradient Accumulation`:** تعطي بطاقة واحدة مع تراكم التدرجات وتنقيط التفعيلات (`Activation Checkpointing`) التكافؤ الرياضي نفسه دون أي كلفة تواصل شبكي (`All-Reduce`) أو أخطاء تزامن.
> 2. **النماذج الجدولية أو الشبكات الصغيرة (`< 50M` معامل) حيث عنق الزجاجة في قراءة البيانات:** توزيع نموذج خفيف يضيع وقته في اتصال `NCCL` وتكرار تحميل البيانات بدلاً من تسريع التدريب.
> 3. **مرحلة التجريب الأولي وبناء خط الأساس (`Prototyping & Debugging`):** ابدأ دائماً بتدريب حتمي على بطاقة واحدة والتحقق من هبوط الخسارة على دفعة صغيرة قبل توسيع التدريب إلى عدة بطاقات أو عقد.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    MB["Micro-Batch k (1..K)<br/>autocast(BF16 / FP16)"] --> LOSS["loss / K<br/>(+ Scale if FP16)"]
    LOSS --> BW["Backward & Accumulate<br/>(LayerNorm/RMSNorm Exact)"]
    BW --> SYNC["DDP Ring All-Reduce<br/>or FSDP2 Reduce-Scatter"]
    SYNC --> CHK{"Finite Grads?<br/>(GradScaler)"}
    CHK -- "Inf / NaN" --> BACK["Skip Step & Scale *= 0.5"]
    CHK -- "Finite" --> OPT["FP32 Master AdamW Step<br/>(12P State Sharded in ZeRO/FSDP2)"]
```

### 1. تخطيط البتات في `IEEE-754` (`FP32` مقابل `BF16` مقابل `FP16`)

| الصيغة | إشارة (`Sign`) | الأس (`Exponent`) | الجزء العشري (`Mantissa`) | أصغر عادي (`Min Normal`) | أصغر دون عادي (`Min Subnormal`) | الحد الأقصى (`Max`) |
| :--- | :-: | :-: | :-: | :---: | :---: | :---: |
| **`FP32`** | `1` | `8` | `23` | $2^{-126} \approx 1.18\times 10^{-38}$ | $2^{-149} \approx 1.40\times 10^{-45}$ | $3.40\times 10^{38}$ |
| **`BF16`** | `1` | `8` | `7` | $2^{-126} \approx 1.18\times 10^{-38}$ | $2^{-133} \approx 9.18\times 10^{-41}$ | $3.39\times 10^{38}$ |
| **`FP16`** | `1` | `5` | `10` | $2^{-14} \approx 6.1035\times 10^{-5}$ | $2^{-24} \approx 5.9605\times 10^{-8}$ | $65{,}504$ |

لاحظ الدقة الرقمية الجوهرية في `FP16`: لا يختفي الرقم فوراً عند $6.1035\times 10^{-5}$؛ بل ينتقل إلى منطقة الأعداد دون العادية (`Subnormals`) بفقدان تدريجي لبتات الدقة حتى $2^{-24} \approx 5.9605\times 10^{-8}$، ثم يصفّر تماماً إلى `0.0` عندما يقل عن $2^{-25} \approx 2.98\times 10^{-8}$. لذلك يضرب `GradScaler` الخسارة في عامل تحجيم $S$ لرفع التدرجات الصغيرة إلى النطاق العادي لصيغة `FP16` قبل الانتشار العكسي.

### 2. مطابقة تراكم التدرجات (`Gradient Accumulation`) واستثناء `BatchNorm`

عند استخدام $K$ دفعات مجهرية متساوية الحجم $\mathcal{B}_1, \dots, \mathcal{B}_K$ (بحجم كلي $K \cdot B$) وخسارة متوسطة على العينات، يتحقق التكافؤ الجبري التام عند خطية دالة الخسارة وعدم اعتماد التطبيع على حجم الدفعة (كما في `LayerNorm` و`RMSNorm`):

$$\frac{1}{K}\sum_{k=1}^{K} \nabla_\theta \mathcal{L}(\mathcal{B}_k) = \frac{1}{K}\sum_{k=1}^{K}\left(\frac{1}{B}\sum_{x \in \mathcal{B}_k} \nabla_\theta \ell(x; \theta)\right) = \nabla_\theta \mathcal{L}\!\left(\bigcup_{k=1}^{K}\mathcal{B}_k\right)$$

أما نسيان القسمة على $K$ فيضاعف التدرج بالضبط $K$ مرة (ما يكافئ ضرب معدل التعلّم في $K$)، كما أن **`BatchNorm`** يكسر هذا التكافؤ لأن المتوسط والتباين يُحسبان على كل دفعة مجهرية $B$ على حدة وليس على الدفعة الكلية $K \cdot B$.

### 3. ذاكرة الحالات في `DDP` و`ZeRO-1/2/3 (FSDP2)` وحجم اتصال `Ring All-Reduce`

لنموذج يحوي $\Psi$ معاملاً يُدرّب بدقة مختلطة `BF16` مع محسن `AdamW` (أوزان `BF16` = $2\Psi$ بايت + تدرجات `BF16` = $2\Psi$ بايت + نسخة أوزان رئيسة `FP32` وعزما `Adam` الأول $m$ والثاني $v$ = $12\Psi$ بايت، أي بإجمالي $16\Psi$ بايت)، تتوزع الذاكرة لكل بطاقة عبر $N$ بطاقة وفق الجدول الدقيق التالي:

$$\text{VRAM}_{\text{DDP}} = 16\Psi, \qquad \text{VRAM}_{\text{ZeRO-1}} = \left(4 + \frac{12}{N}\right)\Psi, \qquad \text{VRAM}_{\text{ZeRO-2}} = \left(2 + \frac{14}{N}\right)\Psi, \qquad \text{VRAM}_{\text{FSDP2/ZeRO-3}} = \frac{16\Psi}{N}$$

فمثلاً لنموذج `7B` معامل على `8` بطاقات، تتطلب حالات `DDP` وحدها `104.3 GiB` لكل بطاقة (تتجاوز `80 GB H100` حتى قبل التفعيلات!)، بينما يخفضها **`FSDP2`** إلى `13.0 GiB` فقط لكل بطاقة. في المقابل يبلغ حجم البيانات المنقولة لكل بطاقة في خطوة **`Ring All-Reduce`** واحدة (إرسالاً واستقبالاً):

$$V_{\text{Ring All-Reduce}} = 2\,\frac{N - 1}{N}\,\Psi \;\text{عناصر} \quad \left(= 2\,\frac{N - 1}{N}\cdot 2\Psi \;\text{بايت لتدرجات BF16}\right)$$

بينما يضيف `FSDP2 / ZeRO-3` عملية `All-Gather` للأوزان في التمرير الأمامي ليصبح حجم الاتصال $1.5\times$ حجم `DDP` مقابل توفير الذاكرة بمعامل $N$.

---

## 3. أعطال التدريب الموزع والدقة المختلطة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان القسمة على `K` في تراكم التدرجات** | انفجار مفاجئ في الخسارة أو تذبذب حاد عند رفع `accum_steps` | جمع $K$ تدرجات دون تطبيع يضخّم التدرج الفعلي $K$ أضعاف | تنفيذ `(loss / accum_steps).backward()` والتحقق بتجربة تطابق `< 1e-5` |
| **2. الاعتماد على `BatchNorm` مع دفعات مجهرية صغيرة** | تراجع الدقة واختلاف التدرج بين `micro_batch=2` و`full_batch=64` | تباين إحصاءات `BatchNorm` الصاخبة على الدفعات الصغيرة | استبدال `BatchNorm` بطبقات `LayerNorm / RMSNorm / GroupNorm` أو `SyncBatchNorm` |
| **3. تصفير تدرجات `FP16` دون $2^{-25}$ أو طفح `65504`** | توقف تعلّم الطبقات العميقة أو ظهور `NaN` في الخسارة | ضيق نطاق أس `FP16` (5 بتات فقط) دون `GradScaler` | استخدام `BF16` على العتاد الحديث أو `FP16 + GradScaler` مع قص التدرج بعد `unscale_` |
| **4. نسيان `DistributedSampler.set_epoch(epoch)` في `DDP`** | تكرار ترتيب البيانات نفسه في كل حقبة وضعف التعميم | تثبيت بذرة خلط البيانات في `DistributedSampler` على `epoch=0` | استدعاء `sampler.set_epoch(epoch)` في مستهل كل حقبة تدريب |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: نطاق التمثيل الحقيقي لصيغة `FP16` مقابل `BF16` وحدود $2^{-14}$ و$2^{-24}$، ومقارنة تطابق تراكم التدرجات مقابل خطأ نسيان `/ K` وفشل `BatchNorm`، ومنحنى ذاكرة `VRAM` لكل بطاقة لنموذج `7B` عبر `DDP` و`ZeRO-1/2` و`FSDP2`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/mixed_precision_ddp_sim.py --out /tmp/sdc_t03_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_distributed_amp_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — Automatic Mixed Precision (AMP)](https://docs.pytorch.org/docs/stable/amp.html) — المرجع الرسمي لاستخدام `torch.amp.autocast` و`GradScaler` واختيار `BF16` مقابل `FP16`.
- [PyTorch Tutorials — Getting Started with Distributed Data Parallel (DDP)](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) — دليل إعداد العمليات الموزعة وتجنب أخطاء المزامنة في `DDP`.
- [PyTorch Documentation — FSDP2 (`torch.distributed.fsdp.fully_shard`)](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) — الواجهة الحديثة لتقسيم الأوزان والتدرجات وحالات المحسن في `PyTorch`.
- [PyTorch Tutorials — Getting Started with Fully Sharded Data Parallel (FSDP)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — دليل تطبيقي لتدريب النماذج الكبيرة عبر `FSDP`.
- [Rajbhandari et al. — ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — الاشتقاق الأصلي لمراحل `ZeRO-1/2/3` ومعادلات استهلاك الذاكرة والاتصال.
- [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) — مقرر ستانفورد المفتوح لأنظمة التدريب الموزع وحساب الذاكرة والدقة المختلطة.

### شروحات فيديو مختارة (YouTube)
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — هندسة التدريب الموزع و`BF16` و`DDP/FSDP` وكفاءة العتاد)*.
- [PyTorch Foundation — Distributed Data Parallel in PyTorch Tutorial Series](https://www.youtube.com/playlist?list=PL_lsbAsL_o2CSuhUhJIiW0IkdT5C2wGWj) *(EN — السلسلة الرسمية من `PyTorch` للتدريب متعدد البطاقات و`torchrun`)*.
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN — تشغيل التدريب الفعّال في `PyTorch` وإدارة الذاكرة على `GPU`)*.

---

[المحطة السابقة: تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استراتيجيات الضبط الدقيق](../14-fine-tuning-strategies/README.md)
