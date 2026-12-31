[المحطة السابقة: نماذج الاستدلال وخوارزمية GRPO وتوسيع حوسبة وقت الاختبار](../16b-reasoning-models-grpo-and-test-time-compute/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: القياس المعياري واختبار الاختراق](../18-benchmarking-and-red-teaming/README.md)

---

# المحطة 17 — `Inference Efficiency, Quantization & Speculative Decoding` | كفاءة الاستدلال والتكميم وفك الترميز التخميني

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/17-inference-efficiency-and-quantization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`40 د` فيزياء نموذج السقف `Roofline` بين مرحلة التعبئة `Prefill` ومرحلة التوليد `Decode` ومعادلات `MHA / GQA / MLA` و`PagedAttention` + `50 د` تنفيذ فك الترميز التخميني غير الفاقد للدقة `Lossless Speculative Decoding` بين نموذجي `Qwen2ForCausalLM` مع إثبات التطابق الجشع وتكافؤ التوزيع العشوائي + `45 د` تكميم أوزان `Qwen2` الحقيقية `INT8` و`Naive INT4` و`AWQ Salient-Scaled INT4` + `45 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 16b — نماذج الاستدلال وخوارزمية `GRPO` وتوسيع حوسبة وقت الاختبار](../16b-reasoning-models-grpo-and-test-time-compute/README.md) · **ملاحظة معمارية:** لتشغيل محركات الخدمة `vLLM` و`SGLang` وإدارة الخوادم الإنتاجية راجع [المسار `08` — المحطة `15a`](../../../08-mlops-deployment/level-3-advanced/15a-llm-inference-engines-and-serving/README.md) بينما تتخصص هذه المحطة في **خوارزميات كفاءة الاستدلال وضغط الأوزان** |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/kv_cache_and_quantization.py`](examples/kv_cache_and_quantization.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_inference_quant_checkpoint.py`](tests/test_inference_quant_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

أثناء توليد النص المتسلسل (`Autoregressive Decoding`) يقرأ المعالج الرسومي كامل أوزان النموذج من ذاكرة `HBM` لإنتاج **رمز واحد فقط** في كل خطوة. لذلك تقع مرحلة التوليد (`Decode`) بعمق داخل المنطقة **المقيّدة بعرض نطاق الذاكرة (`Memory-Bandwidth Bound`)** حيث تبقى أغلب وحدات الحساب (`Tensor Cores`) خاملة. في المقابل تقع مرحلة قراءة السياق الأولي (`Prefill`) داخل المنطقة **المقيّدة بالحوسبة (`Compute-Bound`)** لأنها تعالج مئات أو آلاف الرموز دفعة واحدة.

تستهدف خوارزميات كفاءة الاستدلال الحديثة في `2026` ثلاث جبهات متكاملة لكسر هذا الجدار:

1. **فك الترميز التخميني غير الفاقد للدقة (`Lossless Speculative Decoding`):** يتنبأ نموذج مسوّدة صغير وسريع (`Draft Model`) بعدد $\gamma$ رموز مقبلة، ثم يتحقق منها النموذج الهدف (`Target Model`) **في تمريرة أمامية متوازية واحدة** عبر **الاعتماد بالرفض (`Rejection Sampling`)**، مما يرفع الكثافة الحسابية لمرحلة التوليد ويضاعف السرعة `2×–3×` مع **تطابق رياضي تام** مع توزيع النموذج الهدف.
2. **التكميم المدرك للتفعيلات (`Group-Wise INT8/INT4` و`AWQ`):** تقليص حجم البايتات المقروءة من `HBM` عبر ضغط الأوزان بمجموعات (`group_size=32..128`)، مع حماية نسبة `~1%` من قنوات الأوزان البارزة ذات التفعيلات الضخمة عبر تحجيمها قبل التكميم (`AWQ Salient Channel Protection`).
3. **ضغط ذاكرة السياق (`GQA / MLA / FP8 KV-Cache`) وتجزئة الصفحات (`PagedAttention`):** التخلّص من هدر `60%–80%` الناتج عن الحجز المتجاور لطول السياق الأقصى عبر جداول كتل ثابتة (`Block Tables`) تتيح مضاعفة الدفعات المتزامنة وتشارك البادئات (`Prefix Caching`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تكميم الأوزان (`Weight Quantization`)** | **`FP8 (W8A8)` على بطاقات `Hopper/Blackwell`، و`AWQ / GPTQ INT4 (group_size=128)` أو `torchao` على بطاقات `T4/A10G/L4`** | أبقِ `BF16` الكامل إذا كانت الذاكرة فائضة وحساسية الدقة الرياضية أو البرمجية حرجة | التكميم الساذج على كامل المصفوفة (`Per-Tensor INT4`) دون عزل المجموعات أو حماية القنوات البارزة |
| **تسريع الكمون للطلب الفردي (`Low-Concurrency Decode`)** | **فك الترميز التخميني (`Speculative Decoding` أو `EAGLE / Medusa` أو `N-gram` لمهام التحرير والبرمجة)** | أوقفه عند الدفعات الكبيرة جداً (`Batch >= 64`) عندما يقترب المعالج من حد الحوسبة (`Compute-Bound`) | اختيار نموذج مسوّدة غير متوافق التوزيع ($\alpha < 0.4$) فيتحول إلى عبء إضافي يبطئ التوليد |
| **إدارة ذاكرة `KV-Cache`** | **`GQA / MLA` مع `PagedAttention` (`block_size=16`) وتكميم `KV-Cache` إلى `FP8/INT8` للسياقات الطويلة (`>= 32K`)** | استخدم `FP16 KV-Cache` دون تكميم عند السياقات القصيرة إذا ظهرت حساسية في مهام الاسترجاع الدقيق | حجز مصفوفة متجاورة بطول `max_seq_len` لكل طلب مما يسبّب انهيار `OOM` عند تزايد التزامن |

> **متى لا تستخدم فك الترميز التخميني (`Speculative Decoding`)؟**
> عندما يعمل الخادم تحت ضغط دفعات عالية التزامن (`High Batch Throughput`) ويكون المعالج الرسومي قريباً أصلاً من نقطة الذروة الحسابية (`Ridge Point`)، فإن التحقّق المتوازي لعدد $\gamma$ رموز إضافية يستهلك وحدات الحساب نفسها التي تحتاجها الطلبات المتزامنة الأخرى وقد يخفض الإنتاجية الإجمالية (`tok/s`). استخدمه أساساً لخفض الكمون (`TPOT`) عند التزامن المنخفض إلى المتوسط.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PRM["Prefix Tokens"] --> DRF["Draft Model q(x)<br/>Propose gamma Tokens"]
    DRF --> VER["Target Model p(x)<br/>Single Parallel Forward Pass"]
    VER --> REJ{"Accept with min(1, p/q)?<br/>Greedy: d_i == argmax p_i"}
    REJ -- "All Accepted" --> BON["Sample Bonus Token from p_{gamma+1}"]
    REJ -- "First Reject at i" --> RES["Sample Correction from norm(max(0, p_i - q_i))"]
    BON --> OUT["Lossless Target Distribution"]
    RES --> OUT
```

### 1. قاعدة القبول والتصحيح وتوقّع الرموز في فك الترميز التخميني

بفرض احتمال القبول $\alpha = \mathbb{E}[\min(1, p(x)/q(x))]$ وطول التنبؤ $\gamma$، يُقبل كل رمز مسوّدة باحتمال $\min\!\bigl(1, \frac{p_i(x_i)}{q_i(x_i)}\bigr)$، وعند أول رفض يُسحب رمز التصحيح من التوزيع الباقي المطبّع:

$$p'_i(x) = \frac{\max\bigl(0,\, p_i(x) - q_i(x)\bigr)}{\sum_{v} \max\bigl(0,\, p_i(v) - q_i(v)\bigr)}, \qquad \mathbb{E}[\text{Tokens / Target Pass}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

### 2. التكميم بالمجموعات وتحجيم القنوات البارزة (`AWQ`)

بإيجاد متجه تحجيم القنوات $s_j \propto \bigl(\frac{1}{N}\sum_{n}|X_{n,j}|\bigr)^\alpha$ لتصغير خطأ المخرجات الموزون بالتفعيلات:

$$s^* = \arg\min_{s}\;\Bigl\|W X - Q_{\text{group}}\!\bigl(W \operatorname{diag}(s)\bigr)\operatorname{diag}(s)^{-1} X\Bigr\|_2^2, \qquad \text{SQNR}_{\text{dB}} = 10\log_{10}\frac{\|W\|_2^2}{\|W - \hat{W}\|_2^2}$$

### 3. بصمة ذاكرة `KV-Cache` ومعادلة الكثافة الحسابية (`Roofline`)

$$\text{KV}_{\text{bytes}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b, \qquad \text{KV}_{\text{MLA}} = L \cdot (d_c + d_R) \cdot S \cdot B \cdot b, \qquad I = \frac{\text{FLOPs}}{\text{Bytes}}$$

---

## 3. أعطال كفاءة الاستدلال والتكميم الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تدهور حاد في الإجابات بعد تكميم `INT4`** | قفزة في `BPB` وهبوط تشابه `Logits` (`Cosine < 0.90`) | تدمير قنوات التفعيلات الشاذة (`Outlier Channels`) بالتكميم الساذج | تفعيل `AWQ` بحماية القنوات البارزة وتقليص `group_size` إلى `64` أو `128` مع عينة معايرة ثنائية اللغة |
| **2. تباطؤ فك الترميز التخميني بدلاً من تسريعه** | `Tokens/Pass < 1.3` وارتفاع الكمون | عدم تجانس النموذج المسوّدة مع الهدف ($\alpha < 0.4$) أو تضخيم $\gamma$ أكثر من اللازم | اختيار مسوّدة من نفس العائلة والمقطّع (`Tokenizer`) وتقطيرها أو خفض $\gamma \in \{3, 4\}$ |
| **3. انهيار `OOM` رغم صغر حجم الأوزان** | نفاد الذاكرة عند السياقات الطويلة أو ارتفاع التزامن | إهمال نمو `KV-Cache` أو استخدام حجز متجاور يهدر `> 60%` من الذاكرة | تفعيل `PagedAttention` وحساب `KV-Cache` لأقصى `S × B` وتكميم ذاكرة `KV-Cache` إلى `FP8/INT8` |
| **4. اختلاف مخرجات التكميم بين العربية والإنجليزية** | تحيّز التدهور نحو اللغة العربية بعد المعايرة | معايرة `AWQ / GPTQ` على مجموعة إنجليزية فقط (`WikiText2`) | تضمين نصوص عربية وإنجليزية متوازنة داخل بيانات المعايرة قبل تثبيت معاملات التحجيم |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة (`image/png`)**: مقارنة التوقع النظري بالمقاس لعدد الرموز لكل تمريرة هدف عبر $\gamma \in \{1..5\}$، ومقارنة `FP16` و`INT8` و`Naive INT4` و`AWQ INT4` على أوزان `Qwen2ForCausalLM` الحقيقية، وتقليص بصمة `KV-Cache` بين `MHA` و`GQA` و`MLA` مع هدر `PagedAttention`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/kv_cache_and_quantization.py --out /tmp/sdc_t04_s17.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_inference_quant_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Leviathan et al. (ICML 2023) — Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — الورقة التأسيسية لفك الترميز التخميني وإثبات التكافؤ الرياضي للتوزيع.
- [Lin et al. (MLSys 2024) — AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) — تكميم الأوزان المدرك للتفعيلات وحماية القنوات البارزة `INT4`.
- [Kwon et al. (SOSP 2023) — Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — معمارية `PagedAttention` وإدارة جداول كتل `KV-Cache` في `vLLM`.
- [Ainslie et al. (EMNLP 2023) — GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) — تقليص ذاكرة `KV-Cache` عبر رؤوس المفاتيح والقيم المجمّعة (`Grouped-Query Attention`).
- [Hugging Face — Quantization Overview (INT8 / NF4 / AWQ)](https://huggingface.co/docs/transformers/quantization/overview) — المرجع العملي لمقارنة تقنيات التكميم المدعومة في `transformers`.
- [PyTorch AO (`torchao`) — Official Architecture & Quantization Documentation](https://docs.pytorch.org/ao/stable/index.html) — مكتبة التكميم الرسمية الحديثة من `PyTorch` (`INT4 / INT8 / FP8`).
- [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) — مرجع محرك الاستدلال الإنتاجي و`PagedAttention` وفك الترميز التخميني.

### شروحات فيديو مختارة (YouTube)
- [Tales Of Tensors — Speculative Decoding: 3× Faster LLM Inference with Zero Quality Loss](https://www.youtube.com/watch?v=Qh9cIEelCj4) *(EN — شرح عملي مفصّل لآلية القبول بالرفض وحساب التسريع غير الفاقد للدقة)*.
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN — مدخل واضح لضغط أوزان النماذج اللغوية وتقليل استهلاك الذاكرة)*.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — محاضرات نموذج السقف `Roofline` وكفاءة الاستدلال والأنظمة الإنتاجية)*.

---

[المحطة السابقة: نماذج الاستدلال وخوارزمية GRPO وتوسيع حوسبة وقت الاختبار](../16b-reasoning-models-grpo-and-test-time-compute/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: القياس المعياري واختبار الاختراق](../18-benchmarking-and-red-teaming/README.md)
