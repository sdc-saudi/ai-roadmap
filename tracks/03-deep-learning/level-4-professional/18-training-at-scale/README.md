[المحطة السابقة: الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md)

---

# المحطة 18 — `Training at Scale` | التدريب على نطاق واسع (`Activation Checkpointing` و`FSDP2 / 3D Parallel` و`Scaling Laws`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/18-training-at-scale/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` معادلات `Activation Checkpointing` والذاكرة الثنائية `GiB` والتوازي ثلاثي الأبعاد وقوانين التوسع + `45 د` إثبات تطابق التدرجات عبر `use_reentrant=False` ومقارنة خطط `70B` ووصلات `NVLink` + `45 د` تحليل التكلفة الكلية `Train+Serve TCO` وإتمام `# TODO` + `40 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 17 — الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/scale_allreduce_chinchilla.py`](examples/scale_allreduce_chinchilla.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_training_at_scale_checkpoint.py`](tests/test_training_at_scale_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

توسيع التدريب من بطاقة واحدة إلى عنقود من عشرات أو مئات البطاقات يصطدم بثلاثة حواجز فيزيائية مترابطة: **ذاكرة التفعيلات المتزايدة خطياً مع العمق $L$**، و**حالة النموذج والمحسن (`16` بايت لكل معامل في `AdamW` بالدقة المختلطة)**، و**كلفة التواصل بين البطاقات** عبر وصلات الشبكة. وبالتوازي مع تصميم العنقود، لم تعد قاعدة `Chinchilla` ($D \approx 20 N$) كافية وحدها في 2026؛ لأن النماذج التي تخدم تريليونات الرموز في الإنتاج تتطلب **توسيعاً مُحسَّناً للاستدلال (`Inference-Optimal Over-Training`)** يوازن التكلفة الإجمالية للتدريب والتشغيل (`Total TCO`) إلى جانب **توسيع حوسبة وقت الاختبار (`Test-Time Compute Scaling`)**.

ينفّذ هذا المختبر في `PyTorch 2.x` ثلاث تجارب ومحللات كمّية دقيقة:
- **نقاط فحص التفعيلات الحقيقية (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`):** بناء مكدس عميق من `8` كتل `Pre-Norm RMSNorm + SwiGLU` وإثبات **التطابق العددي التام للتدرجات (`max_grad_abs_diff < 1e-5`)** بين الانتشار العكسي القياسي ونظيره المعتمد على إعادة الحساب، مع نمذجة الهبوط الحاد في ذاكرة التفعيلات (من $O(L)$ إلى $O(\sqrt{L})$ أو $O(1)$ للكتلة) مقابل زيادة حوسبة قدرها `~1/3` فقط (`1.333x`).
- **مخطط التوازي ثلاثي الأبعاد (`DP / FSDP2 / TP / PP`) والوصلات الحديثة بوحدة `GiB` الثنائية الدقيقة ($2^{30}$ بايت):** تفصيل دقيق لكل بطاقة لنموذجي `7B` و`70B` أمام سقف `H100 (80 GiB)` و`B200 (192 GiB)`، وحساب فقاعة خط الأنابيب (`1F1B Pipeline Bubble`)، وقياس كفاءة `Ring AllReduce` على وصلات `B200 NVLink 5 (1800 GB/s)` و`H100 NVLink 4 (900 GB/s)` مقابل `InfiniBand NDR (400 Gbps)` و`100GbE`.
- **محلل قوانين التوسع الحديثة (`Chinchilla` مقابل `Over-Training` مقابل `Test-Time Compute`):** حل معادلة تساوي الخسارة (`Iso-Loss`) لنموذج `Hoffmann` لإثبات أن الإفراط المدروس في رموز التدريب ($D \gg 20 N$، مثل تدريب نموذج أصغر على `200x`–`400x` رمز/معامل) يخفض التكلفة الحسابية الإجمالية للتدريب والخدمة (`6ND + 2ND_inf`) بأكثر من `35%` عند حجم استدلال إنتاجي مرتفع.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تدريب نماذج متوسطة وكبيرة (`7B`–`70B`) عبر عقد متعددة** | **`FSDP2` (تجزئة الأوزان والتدرجات والمحسن) + `Selective Activation Checkpointing` + `BF16` أو `FP8`** | أضف `Tensor Parallelism (TP=4/8)` داخل العقدة المزوّدة بوصلة `NVLink` فقط عندما تعجز شريحة `FSDP2` وحدها عن احتواء تفعيلات السياق الطويل | تفعيل `TP` عبر شبكة `Ethernet` بطيئة بين عقدتين، أو القفز إلى `Pipeline Parallelism` قبل استنفاد `FSDP2` |
| **تدريب نماذج ضخمة تتجاوز مئات المليارات (`> 100B`)** | **توازي ثلاثي الأبعاد `3D Parallelism`: `TP` داخل العقدة (`NVLink`) + `PP (1F1B)` و`FSDP2/DP` بين العقد** | أضف `Context Parallelism (CP)` عندما يتجاوز طول السياق `32K`–`128K` وتهيمن تفعيلات الانتباه | اختيار عدد دفعات مصغّرة `m` صغير مع `PP` مما يضخم فقاعة الانتظار $\frac{p-1}{p-1+m}$ |
| **تخطيط حجم النموذج ورموز التدريب لمنتج عالي الاستخدام** | **الإفراط المحسوب في التدريب (`D/N = 100–200+`) لتقليل كلفة الاستدلال الإجمالية (`Train + Serve TCO`)** | التزم بنسبة `Chinchilla (20x)` فقط في النماذج البحثية المؤقتة التي لن تخدم حجماً ضخماً من الاستعلامات | تدريب نموذج ضخم ناقص التدريب (`Undertrained`) يرهق خوادم الاستدلال لاحقاً (راجع [المسار 08 — المحطة 18](../../../08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/README.md)) |

> **متى تزيد `Parallelism` فتبطئ التدريب؟**
> 1. **تفعيل `Tensor Parallelism (TP)` عبر وصلات بينية بطيئة (`PCIe` أو `100GbE`):** يتطلب `TP` عمليتي `All-Reduce` متزامنتين في كل طبقة محوّل داخل المسار الحرج؛ فإذا لم تعمل على `NVLink` عالي النطاق (`900`–`1800 GB/s`) يتوقف الحساب بانتظار الشبكة وتنخفض كفاءة استخدام المسرّعات (`MFU`) بشدة.
> 2. **إضافة `FSDP2 / ZeRO-3` أو `PP` لنموذج يتسع أصلاً في ذاكرة البطاقة:** تجزئة الأوزان تفرض اتصال `All-Gather` قبل كل طبقة و`Reduce-Scatter` بعدها، كما تضيف `Pipeline Parallelism` فقاعة خمول $\frac{p-1}{p-1+m}$؛ لذلك إذا كان النموذج يتسع مع `DDP` أو `ZeRO-1/2` فلا تُجزّئ الأوزان بلا داعٍ!
> 3. **تضخيم حجم الدفعة الكلية (`Global Batch Size`) فوق الحجم الحرج (`Critical Batch Size`):** رفع عدد بطاقات `DP` دون تقليل الدفعة لكل بطاقة يرفع عدد الرموز في الخطوة إلى نقطة تقل فيها الفائدة الإحصائية لكل خطوة، فيزداد زمن التقارب بدلاً من أن يقل.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CKPT["1. Activation Checkpointing<br/>Exact Grad Parity (< 1e-5) · O(1) Block RAM"] --> PAR3D["2. 3D Parallelism (Binary GiB)<br/>FSDP2 + TP (NVLink) + PP (1F1B Bubble)"]
    PAR3D --> COMM["3. Ring AllReduce Efficiency<br/>H100 900 GB/s & B200 1800 GB/s vs 100GbE"]
    COMM --> SCAL["4. Modern Scaling Laws<br/>Chinchilla 6ND vs Total TCO 6ND + 2ND_inf"]
```

### 1. مقايضة الذاكرة والحوسبة في `Activation Checkpointing`

في التدريب القياسي، يستهلك التمرير الأمامي وحدة حوسبة واحدة والخلفي وحدتين ($1 + 2 = 3$). عند تفعيل إعادة الحساب لكل كتلة، تهبط ذاكرة التفعيلات من $O(L)$ إلى حفظ حدود الكتل زائد مساحة عمل كتلة واحدة فقط، مقابل تمرير أمامي إضافي واحد:

$$\text{FLOPs}_{\text{ckpt}} = \frac{1 + 1 + 2}{1 + 2}\,\text{FLOPs}_{\text{std}} = \frac{4}{3}\,\text{FLOPs}_{\text{std}} \approx 1.333\times$$

### 2. الذاكرة الثنائية لكل بطاقة في `FSDP2 / 3D Parallelism` وفقاعة `1F1B`

لإجمالي $P$ معاملاً في `AdamW` بالدقة المختلطة (`2B` أوزان `BF16` + `2B` تدرجات + `12B` حالات `FP32` = `16` بايت/معامل)، ومع توازي نماذج $N_{\text{mp}} = N_{\text{tp}} \cdot N_{\text{pp}}$ وتوازي بيانات $N_{\text{dp}}$ بوحدة الغيغابايت الثنائي (`GiB` = $2^{30}$ بايت):

$$\text{StateGiB}_{\text{FSDP2}} = \frac{16 \cdot P}{N_{\text{tp}} \cdot N_{\text{pp}} \cdot N_{\text{dp}} \cdot 2^{30}}, \qquad \text{Bubble}_{1\text{F}1\text{B}} = \frac{p - 1}{p - 1 + m}$$

أما زمن مزامنة التدرجات عبر `Ring AllReduce` على $N$ بطاقات بوصلة أحادية الاتجاه سعتها $B_{\text{uni}}$:

$$T_{\text{AllReduce}} = \frac{2 \cdot \frac{N - 1}{N} \cdot M_{\text{bytes}}}{B_{\text{uni}}}, \qquad \eta_{\text{scale}} = \frac{T_{\text{compute}}}{T_{\text{compute}} + T_{\text{AllReduce}}}$$

### 3. قوانين التوسع: `Chinchilla` مقابل التكلفة الإجمالية للتدريب والخدمة (`TCO`)

تحدد `Chinchilla` النقطة المثلى لحوسبة التدريب وحدها عند $C_{\text{train}} \approx 6 N D$ ونسبة $D \approx 20 N$، لكن عند خدمة $D_{\text{inf}}$ رمزاً خلال عمر النموذج تصبح معادلة التكلفة الكلية مع قيد تساوي الخسارة $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$:

$$C_{\text{total}}(N, D) = \underbrace{6 N D}_{\text{Training FLOPs}} + \underbrace{2 N D_{\text{inf}}}_{\text{Lifetime Serving FLOPs}}$$

كلما تضخّم $D_{\text{inf}}$، انتقلت نقطة الحد الأدنى لقيمة $C_{\text{total}}$ نحو نموذج أصغر حجماً ($N$ أصغر) مُدرَّب لفترة أطول بكثير ($D / N \gg 20$).

---

## 3. أعطال التدريب واسع النطاق ودليل الإصلاح السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. خلط الغيغابايت العشري (`1e9`) بالثنائي (`2^30`) وإغفال `Adam`** | نفاد مفاجئ في `VRAM` (`OOM`) عند تشغيل `7B` على `H100 80 GiB` | نموذج `7B` يستهلك `104.31 GiB` لحالات `AdamW` وحدها قبل التفعيلات (`DDP` يفشل!) | الحساب الصارم بوحدة `2^30` بايت وتفعيل `FSDP2` مع `Activation Checkpointing` |
| **2. استخدام `use_reentrant=True` القديم مع `FSDP2` أو تدرجات مجمدة** | تدرجات مفقودة أو أخطاء `DDP/FSDP` خفية أثناء الإعادة | المسار القديم يعاني قيوداً مع الرسوم الديناميكية وخطافات `FSDP` | تمرير `use_reentrant=False` صراحةً في `torch.utils.checkpoint.checkpoint` |
| **3. تشغيل تواصل كثيف عبر شبكة `100GbE` البطيئة** | انخفاض كفاءة التوسع دون `15%` وخمول بطاقات `GPU` | طغيان زمن `AllReduce` (`~1960ms`) على زمن الحساب (`180ms`) | حصر التواصل الكثيف (`TP`/`FSDP2` عالي التردد) داخل `NVLink` أو `InfiniBand NDR` مع تراكب الاتصال بالحساب |
| **4. اختيار حجم النموذج وفق `Chinchilla 20x` فقط لخدمة واسعة** | فاتورة استدلال عالية جداً مقارنة بالمتوقع | إهمال حد $2 N D_{\text{inf}}$ الذي يهيمن على التكلفة الكلية عند ملايين المستخدمين | استخدام `Iso-Loss TCO` لاختيار نسبة $D/N$ مثلى (الإفراط المدروس في التدريب) وتكملة الصعوبة عبر `Test-Time Compute` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: هبوط ذاكرة التفعيلات عبر العمق $L$ مع شارة تطابق تدرجات `checkpoint(..., use_reentrant=False)`، وتوزيع ذاكرة `70B` بوحدة `GiB` أمام سقفي `H100` و`B200`، ومنحنى `Iso-Loss TCO` بين `Chinchilla` والإفراط المدروس في التدريب، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/scale_allreduce_chinchilla.py --out /tmp/sdc_t03_s18.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_training_at_scale_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — `torch.utils.checkpoint` (Activation Checkpointing)](https://docs.pytorch.org/docs/stable/checkpoint.html) — التوثيق الرسمي لإعادة حساب التفعيلات وأفضلية `use_reentrant=False`.
- [PyTorch Tutorials — Getting Started with FSDP](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — الدليل الرسمي لتجزئة المعاملات والتدرجات وحالات المحسّن في `PyTorch`.
- [Hoffmann et al. — Training Compute-Optimal LLMs (Chinchilla)](https://arxiv.org/abs/2203.15556) — الاشتقاق التجريبي لمعادلة الخسارة البارامترية وتخصيص `C = 6 N D`.
- [Rajbhandari et al. — ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — التحليل التأسيسي لمراحل تجزئة الذاكرة `ZeRO-1/2/3`.
- [Snell et al. — Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) — تحليل توسيع حوسبة وقت الاستدلال مقابل تضخيم عدد المعاملات.
- [JAX Scaling Book — How to Parallelize Transformer Training (3D Parallelism)](https://jax-ml.github.io/scaling-book/training/) — مرجع عملي لموازنة `FSDP` و`TP` و`PP` وحساب الذاكرة والتواصل.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(EN — نظرة هندسية شاملة على التدريب واسع النطاق وقوانين التوسع)*.
- [PyTorch Foundation — Distributed Data Parallel in PyTorch Tutorial Series](https://www.youtube.com/playlist?list=PL_lsbAsL_o2CSuhUhJIiW0IkdT5C2wGWj) *(EN — أساسيات التدريب الموزع وتنسيق التدرجات في `PyTorch`)*.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — هندسة التدريب الموزع و`FSDP` وقوانين التوسع الحديثة)*.

---

[المحطة السابقة: الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md)
