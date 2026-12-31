[المحطة السابقة: مشروع المستوى المتقدم](../../level-3-advanced/project-fine-tune-benchmark-advanced-model/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md)

---

# المحطة 16 — `Architecture Selection & Benchmarking` | اختيار المعمارية والقياس المعياري (`MoE` و`Roofline` و`torch.profiler`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/16-architecture-selection-and-benchmarking/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معادلات `MoE` وذاكرة التفعيلات ونموذج `Roofline` + `40 د` تدريب `SparseMoEFFN` وتشخيص انهيار الخبراء وموازنة الحمل + `35 د` تشغيل `torch.profiler` و`torch._dynamo.explain` وإتمام `# TODO` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتقدم — ضبط دقيق ومقارنة معيارية لنموذج متقدم](../../level-3-advanced/project-fine-tune-benchmark-advanced-model/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/arch_pareto_benchmark.py`](examples/arch_pareto_benchmark.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_arch_profiling_checkpoint.py`](tests/test_arch_profiling_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لا يقتصر اختيار المعمارية في هندسة النماذج الإنتاجية على مقارنة الدقة النظرية أو عدّ المعاملات الإجمالية؛ بل يتطلب تحليلاً كمّياً دقيقاً لعنق الزجاجة الفعلي على العتاد: هل العملية مقيّدة بعرض نطاق الذاكرة (`Memory-Bandwidth Bound`) أم بالقدرة الحسابية (`Compute Bound`)؟ وما أثر طول السياق وعدد الرؤوس $H$ على ذاكرة التفعيلات؟ وكيف تفصل معماريات **مزيج الخبراء المتناثر (`Sparse Mixture-of-Experts — MoE`)** بين السعة المعرفية الإجمالية وبين عدد المعاملات النشطة لكل رمز (`Active Parameters per Token`)؟

ينفّذ هذا المختبر في `PyTorch 2.x` ثلاث ركائز هندسية حقيقية بالكامل دون أرقام تقديرية مخترعة:
- **معمارية `SparseMoEFFN` بموجّه `Top-k` وخسارة موازنة الحمل (`Switch Auxiliary Load-Balancing Loss`):** تدريب حقيقي يفضح ظاهرة **انهيار الخبراء (`Expert Collapse`)** عند غياب الموازنة (حيث يحتكر خبيران معظم الرموز وتنخفض إنتروبيا التوجيه)، مقابل استعادة التوزيع المتوازن بدقة تحقق مرتفعة مع تنشيط أقل من `50%` من معاملات الشبكة لكل رمز مقارنة بالنسخة الكثيفة (`Dense SwiGLU`).
- **محلل ذاكرة التفعيلات الدقيق ونموذج `Roofline` على مواصفات `H100 SXM`:** حساب دقيق بالبايت الثنائي (`MiB`/`GiB`) لكل طبقة شاملاً مصفوفات درجات الانتباه $2 B H S^2$ (بإدراج عدد الرؤوس $H$ الصحيح!) وتفعيلات `SwiGLU` الوسيطة، مع حساب الكثافة الحسابية $\text{OI} = \text{FLOPs}/\text{Bytes}$ للفصل الصريح بين العمليات المقيّدة بالذاكرة (`RMSNorm` و`SiLU` و`Decode GEMV`) وبين عمليات ضرب المصفوفات المقيّدة بالحوسبة (`Prefill GEMM` و`FlashAttention`).
- **التحليل الحي بالأدوات الرسمية (`torch.profiler.profile` و`torch._dynamo.explain`):** قياس زمن المعالج الذاتي لكل عامل (`Self CPU Time`) ورصد **انقطاعات الرسم البياني (`Graph Breaks`)** الناتجة عن فروع Python المعتمدة على القيم مثل `if x.sum().item() > 0:` مقارنةً بالبديل المتجهي الخالي من الانقطاعات `torch.where(...)` (`graph_break_count == 0`). في بيئة `CI/pytest` نستخدم `torch._dynamo.explain` و`backend="eager"` للحفاظ على سرعة الاختبارات، بينما يُفعَّل `torch.compile(model, backend="inductor")` على `Colab T4/A100` لتحقيق دمج النوى (`Kernel Fusion`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مهمة قياسية بميزانية `VRAM` وبيانات متوسطة** | **معمارية كثيفة حديثة (`Dense Pre-Norm RMSNorm + SwiGLU + GQA`) مع قياس حقيقي على العتاد المستهدف** | انتقل إلى `Sparse MoE` فقط عند الحاجة لسعة معرفية ضخمة بزمن توليد منخفض مع توفر `VRAM` كافية لجميع الخبراء | اختيار `MoE` بحجة الحداثة دون توفر ذاكرة لاستيعاب الأوزان الكاملة أو دون خسارة موازنة الحمل |
| **تسريع نموذج `PyTorch 2.x` للإنتاج** | **تشخيص `torch.profiler` أولاً + إزالة انقطاعات `torch._dynamo.explain` ثم `torch.compile(backend="inductor")`** | استخدم محركات تقديم متخصصة مثل `vLLM` أو `SGLang` للنماذج اللغوية الكبيرة (انظر [المسار 08 — المحطة 15a](../../../08-mlops-deployment/level-3-advanced/15a-llm-inference-engines-and-serving/README.md)) | استدعاء `.item()` أو `print()` أو تحويلات `NumPy` داخل دالة `forward()` مما يحطّم الرسم البياني ويجبر المزامنة |
| **تحسين كلفة الاستدلال والاستجابة (`Latency SLO`)** | **مقارنة حدود `Pareto` الفعلية (الكمون المقاس مقابل الدقة) ومراجعة التكلفة عبر [المسار 08 — المحطة 18](../../../08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/README.md)** | ابدأ بنموذج خفيف (`MLP` أو `CNN` مدمج) كخط أساس قبل الانتقال إلى `Transformer` | تقدير الزمن بقسمة `FLOPs` على ثابت عشوائي وإهمال عرض نطاق ذاكرة `HBM` |

> **متى لا تحتاج بنية `MoE`؟**
> 1. **القيود الصارمة على ذاكرة البطاقة (`VRAM-Bound Deployment`):** رغم أن `MoE` تقلّل العمليات الحسابية لكل رمز (`Active Params`)، فإن جميع أوزان الخبراء يجب أن تبقى مقيمة في ذاكرة `HBM` (فمثلاً نموذج `8x7B` يحتاج ذاكرة تقارب `47B` معاملاً لا `13B`!).
> 2. **البيانات المحدودة أو الضبط الدقيق الصغير (`Small Fine-Tuning Datasets`):** السعة العالية لخبراء متعددين تجعل `MoE` أسرع عرضة لفرط التخصيص (`Overfitting`) وعدم استقرار التوجيه مقارنة بنموذج كثيف مكافئ في المعاملات النشطة.
> 3. **بيئات الحافة (`Edge / Batch=1 Low-RAM`) أو التواصل البطيء بين البطاقات:** عند توزيع الخبراء عبر بطاقات متعددة (`Expert Parallelism`) يضيف اتصال `All-to-All` عبء كمون مرتفعاً إذا لم تتوفر وصلات عالية السرعة (`NVLink`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    MOE["1. SparseMoEFFN (Top-k)<br/>Switch Aux Loss vs Collapse"] --> ACT["2. Exact Activation RAM<br/>2*B*H*S^2 + SwiGLU Intermediates"]
    ACT --> ROOF["3. H100 Roofline Model<br/>OI = FLOPs / Bytes vs Ridge Point"]
    ROOF --> PROF["4. torch.profiler & Dynamo<br/>Eliminate Graph Breaks (torch.where)"]
```

### 1. خسارة موازنة الحمل في مزيج الخبراء المتناثر (`Switch Auxiliary Loss`)

عندما يوجّه الموجّه كل رمز إلى أعلى $k$ خبراء من أصل $E$ خبيراً، نحسب نسبة شرائح التوجيه الفعلية $f_e$ التي استقبلها الخبير $e$ ومتوسط احتمال التوجيه $P_e$ عبر الدفعة، ثم نضيف خسارة موازنة الحمل المساعدة:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{e=1}^{E} f_e \, P_e, \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \mathcal{L}_{\text{aux}}$$

عندما يتوزع الحمل بالتساوي التام ($f_e = P_e = 1/E$) تصل قيمة $E \sum f_e P_e$ إلى حدّها الأدنى البالغ $1.0$، بينما ترتفع بقوة كلما احتكر خبير واحد معظم الرموز.

### 2. المعادلة الدقيقة لذاكرة تفعيلات المحوّل (`Exact Transformer Activation RAM`)

لحفظ التفعيلات اللازمة للانتشار العكسي في طبقة محوّل واحدة (دون `Activation Checkpointing`) بحجم دفعة $B$ وطول سياق $S$ وبُعد مخفي $d$ وعدد رؤوس انتباه $H$ وبُعد `SwiGLU` قدره $d_{\text{ff}}$ ودقة `BF16` ($b = 2$ بايت):

$$\text{ActBytes}_{\text{layer}} = b \cdot \Big(\underbrace{2 B H S^2}_{\text{Attention Scores + Softmax}} + \underbrace{7 B S d}_{\text{QKV / Out / RMSNorm}} + \underbrace{3 B S d_{\text{ff}}}_{\text{SwiGLU Gate/Up/Prod}}\Big)$$

لاحظ أن إغفال عدد الرؤوس $H$ في الحد التربيعي $2 B H S^2$ خطأ هندسي فادح يُقلل تقدير الذاكرة بمقدار `32x` في نموذج ذي `32` رأساً!

### 3. نموذج `Roofline` ونقطة الحافة (`Ridge Point`)

تحدّد الكثافة الحسابية (`Operational / Arithmetic Intensity`) سقف الأداء القابل للتحقيق على أي مسرّع ذي ذروة حوسبة $P_{\text{peak}}$ وعرض نطاق ذاكرة $B_{\text{HBM}}$:

$$\text{OI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}, \qquad \text{OI}_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}}, \qquad P_{\text{attainable}} = \min\!\big(P_{\text{peak}},\; \text{OI} \cdot B_{\text{HBM}}\big)$$

على بطاقة `H100 SXM` (`BF16`: $P_{\text{peak}} = 989\text{ TFLOP/s}$ و$B_{\text{HBM}} = 3350\text{ GB/s}$) تبلغ نقطة الحافة $\text{OI}_{\text{ridge}} \approx 295\text{ FLOP/Byte}$؛ أي إن أي عامل بكثافة أقل من `295` يكون **مقيّداً بعرض نطاق الذاكرة (`Memory-Bound`)** ولا ينفعه تسريع وحدات الضرب فقط دون دمج النوى (`Operator Fusion`).

---

## 3. أعطال اختيار المعمارية والقياس المعياري ودليل الإصلاح السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار الخبراء في `Sparse MoE`** | استحواذ `1`–`2` خبير على معظم الرموز وانخفاض الإنتروبيا المطبّعة دون `0.70` | غياب خسارة موازنة الحمل مما يغذي حلقة «الفائز يأخذ الكل» في تدرجات الموجّه | إضافة خسارة `Switch` المساعدة ($\mathcal{L}_{\text{aux}} = \alpha E \sum f_e P_e$) وضبط معامل $\alpha$ |
| **2. تقدير ناقص لذاكرة التفعيلات عند طول سياق كبير** | نفاد مفاجئ في `VRAM` (`OOM`) عند رفع السياق من `512` إلى `2048` | نسيان ضرب مصفوفة الانتباه في عدد الرؤوس $H$ أو إغفال تفعيلات `SwiGLU` الثلاث | اعتماد المعادلة الكاملة شاملة $2 B H S^2$ أو تفعيل `FlashAttention` و`Activation Checkpointing` |
| **3. انقطاعات الرسم البياني في `torch.compile`** | غياب التسريع المتوقع وارتفاع زمن استدعاء بايثون في `torch.profiler` | وجود فرع شرطي يعتمد على `.item()` يجبر مزامنة `Host-Device` ويقسم الرسم البياني | فحص النموذج عبر `torch._dynamo.explain` واستبدال الفرع الشرطي بعملية متجهية `torch.where(...)` |
| **4. قياس كمون زائف بلا تسخين (`Warmup`) أو بصيغة `FLOPs / const`** | قرارات معمارية خاطئة تتجاهل العمليات المقيّدة بعرض نطاق الذاكرة | إغفال تكلفة التهيئة الأولية وحساب `Roofline` لعرض نطاق `HBM` | قياس الوسيط بعد دورات تسخين حقيقية مع تزامن `torch.cuda.synchronize()` على `GPU` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: توزيع رموز خبراء `MoE` (المنهار مقابل المتوازن)، ومنحنى `H100 Roofline` اللوغاريتمي، وتفصيل أبطأ عوامل `torch.profiler` مع نتيجة فحص انقطاعات `Dynamo`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/arch_pareto_benchmark.py --out /tmp/sdc_t03_s16.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_arch_profiling_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Tutorials — PyTorch Profiler Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — الدليل الرسمي لقياس زمن وذاكرة كل عامل داخل `PyTorch`.
- [PyTorch Documentation — `torch.compiler` FAQ & Graph Breaks](https://docs.pytorch.org/docs/stable/torch.compiler_faq.html) — المرجع الرسمي لتشخيص انقطاعات الرسم البياني باستخدام `torch._dynamo.explain` وإصلاحها.
- [Fedus, Zoph & Shazeer — Switch Transformers: Scaling to Trillion Parameter Models (MoE)](https://arxiv.org/abs/2101.03961) — الورقة التأسيسية لموجّه `MoE` المتناثر وخسارة موازنة الحمل المساعدة.
- [Jiang et al. — Mixtral of Experts](https://arxiv.org/abs/2401.04088) — تحليل عملي لمعمارية `Top-2 Sparse MoE` ومفاضلة المعاملات النشطة مقابل الكلية.
- [JAX Scaling Book — How to Think About Roofline Performance](https://jax-ml.github.io/scaling-book/roofline/) — اشتقاق هندسي مرجعي لنموذج `Roofline` ونقطة الحافة والفرق بين التقييد بالذاكرة والحوسبة.
- [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) — حساب `FLOPs` وذاكرة التفعيلات وقياس الكمون والأنظمة المعمارية الحديثة.

### شروحات فيديو مختارة (YouTube)
- [PyTorch Foundation — torch.compile: The Missing Manual](https://www.youtube.com/watch?v=rew5CSUaIXg) *(EN — كيف يعمل `TorchDynamo` واكتشاف انقطاعات الرسم البياني وتجنبها عملياً)*.
- [Umar Jamil — Attention Is All You Need (Math & Code)](https://www.youtube.com/watch?v=bCz4OMemCcA) *(EN — تحليل أبعاد مصفوفات الانتباه وحساب المعاملات والذاكرة بدقة)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — المفاضلة المعمارية بين الدقة والكمون وحجم الذاكرة)*.

---

[المحطة السابقة: مشروع المستوى المتقدم](../../level-3-advanced/project-fine-tune-benchmark-advanced-model/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md)
