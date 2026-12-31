[المحطة السابقة: ما بعد التدريب ومواءمة DPO وSimPO وORPO](../11b-post-training-sft-dpo-and-alignment/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md)

---

# المحطة 12b — `Long-Context Internals: RoPE/YaRN, ColBERT MaxSim & KV Cache vs. RAG` | معمارية السياق الطويل وتمديد `RoPE` والتفاعل المتأخر `ColBERT` وموازنة كاش `KV` مقابل `RAG`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/12b-long-context-caching-vs-rag/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`45 د` رياضيات وتنفيذ تمديد `RoPE` في `PyTorch`: القياسي مقابل `PI` و`NTK-Aware` و`YaRN` + اختبار `Qwen2Config` الحي + `35 د` قياس استدعاء الإبرة في كومة القش `NIAH` ثنائية اللغة وتدهور المنتصف + `45 د` بناء `ColBERT MaxSim` في `PyTorch` ومقارنته بالتضمين الكثيف أحادي المتجه على فقرات عربية متعددة القفزات + `40 د` نموذج تعادل التكلفة والكمون `KV Prefix-Cache vs Hybrid RAG` والدفتر وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 11b — ما بعد التدريب ومواءمة التفضيلات](../11b-post-training-sft-dpo-and-alignment/README.md) · لأنماط البحث الهجين (`BM25 + Qdrant + Reranker`) راجع [المسار `01` — المحطة `10`: الاسترجاع المتقدم وإعادة الترتيب](../../../01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/README.md) · ولأنماط تطبيقات هندسة السياق وضغط المحادثات راجع [المسار `01` — المحطة `11b`: هندسة السياق وأنماط السياق الطويل](../../../01-ai-engineering/level-3-advanced/11b-context-engineering-and-long-context-patterns/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/long_context_rope_colbert_lab.py`](examples/long_context_rope_colbert_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_long_context_checkpoint.py`](tests/test_long_context_checkpoint.py) |

> **تموضع هذه المحطة ضمن الخريطة (بلا تكرار مع المسار `01`):** دُمج تنفيذ البحث الهجين وإعادة الترتيب التطبيقي في مرجعه الموحّد داخل [المسار `01` — المحطة `10`](../../../01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/README.md)، كما غطّت [المحطة `01/11b`](../../../01-ai-engineering/level-3-advanced/11b-context-engineering-and-long-context-patterns/README.md) أنماط هندسة السياق التطبيقية (`Prompt Caching API` وضغط الجلسات). أما هذه المحطة فتغوص في **البنية الداخلية لنماذج اللغة (`NLP / LLM Internals`)**: لماذا ينهار الترميز الدوراني `RoPE` خارج طول التدريب، كيف ينقذه **`YaRN`** بتدرج الترددات وتصحيح حرارة الانتباه، كيف تتفوّق بنية **`ColBERT MaxSim`** متعددة المتجهات على التضمين أحادي المتجه في النصوص العربية متعددة القفزات، وكيف تحسب نقطة تعادل `KV Prefix-Cache` مقابل `Hybrid RAG`.

---

## 1. المشكلة الهندسية والقرار المعماري

امتلاك نموذج لغوي يعلن عن نافذة سياق `128K` أو `1M` رمز لا يعني أنه يسترجع بدقة متساوية في كل موضع أو أنه أرخص من الاسترجاع. تنشأ أربعة تحديات معمارية جوهرية عند بناء أنظمة وثائق طويلة بالعربية والإنجليزية:

1. **انهيار تمديد `RoPE` خارج سياق التدريب (`RoPE Extrapolation Collapse`):** يعتمد `RoPE` على دوران أزواج الأبعاد بترددات هندسية $\theta_i = b^{-2i/d}$. عند تجاوز طول التدريب $L_{\text{train}}$، تواجه الأبعاد منخفضة التردد زوايا دوران لم ترَها قط فترتفع انتروبيا الانتباه (`Attention Entropy`) بشكل حاد. يقوم الاستيفاء الخطي (`Position Interpolation — PI`) بضغط جميع الترددات بالتساوي مما يطمس التمييز الموضعي بين الرموز المتجاورة ($\Delta m = 1$)؛ بينما يحافظ **`YaRN`** على الترددات العالية دون ضغط، ويطبق تدرجاً خطياً على الترددات المتوسطة، ويستوفي الترددات المنخفضة فقط، مع إضافة معامل حرارة انتباه $\sqrt{1/t} = 0.1 \ln(s) + 1$ لتثبيت حدة التوزيع.
2. **تدهور المنتصف في استدعاء الإبرة (`Bilingual NIAH — Lost in the Middle`):** حتى عند توسيع النافذة، يميل الانتباه إلى التركيز على الرموز الأولى (`Attention Sinks`) والرموز الأخيرة (`Recency Bias`) مما يصنع منحنى استدعاء على شكل حرف `U` تهبط فيه الدقة عند منتصف الوثائق العربية والإنجليزية (`50%` عمق).
3. **اختناق المتجه الأحادي مقابل التفاعل المتأخر (`ColBERT MaxSim`):** عند ضغط فقرة عربية طويلة متعددة الحقائق في متجه واحد (`Mean Pooling`)، تغلب الكلمات المكررة على الحقيقة الفرعية الدقيقة (مثل `"إشعار سدايا خلال 72 ساعة"`). تحل بنية **`ColBERT MaxSim`** هذه المشكلة بالاحتفاظ بمتجه لكل رمز، ثم جمع أعلى تشابه جيب تمام يلتقطه كل رمز في الاستعلام أمام رموز الفقرة: $S_{\text{MaxSim}}(Q, D) = \sum_i \max_j (\hat{q}_i^\top \hat{d}_j)$.
4. **موازنة `KV Prefix-Cache` مقابل `Hybrid RAG` بالتكلفة والكمون (`TCO & TTFT`):** لحجم وثائق صغير نسبياً وتحديثات بطيئة، يتفوّق تخزين البادئة في كاش `KV` بخصم القراءة (`0.10x`) ويُلغي أخطاء التقطيع؛ لكن عند تجاوز نقطة التعادل (`Break-Even Corpus Tokens`) أو ارتفاع وتيرة التحديثات (`Update Churn`) تصبح فاتورة `KV Cache` وزمن أول رمز (`TTFT`) أسوأ بكثير من `Hybrid RAG + ColBERT`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **توسيع طول السياق لنموذج `LLM` مفتوح الوزن (`4x–16x`)** | **`YaRN` (تدرج الترددات + معامل حرارة الانتباه $\sqrt{1/t}$) مع ضبط قصير على سياق طويل** | استخدم `NTK-Aware` للتجربة السريعة دون إعادة تدريب عند معامل توسّع صغير (`2x`) | استخدام `Standard RoPE` خارج طول التدريب أو `PI` الخطي الذي يُضعف الدقة الموضعية القريبة |
| **قاعدة معرفة مستقرة بحجم `10K–45K` رمز (`QPH >= 100`)** | **تمرير السياق الكامل مع `KV Prefix-Cache` (`vLLM Automatic Prefix Caching` أو `Provider Cache`)** | انتقل إلى `Hybrid RAG` فور ارتفاع معدل تحديث الوثائق أو نمو القاعدة فوق نقطة التعادل | بناء منظومة فهرسة معقدة لكتيّب سياسات صغير وثابت يمكن تخزينه في كاش `KV` |
| **موسوعة مؤسسية ضخمة (`>= 100K–50M` رمز) أو استعلامات عربية متعددة القفزات** | **`Hybrid RAG` (راجع `01/10`) مع التفاعل المتأخر `ColBERT MaxSim` (أو `BGE-M3 Multi-Vector`)** | استخدم `Tiered Cache + RAG` بتثبيت ملخص النظام والسياسات في كاش `KV` واسترجاع المقاطع المتغيرة | حشو مئات الآلاف من الرموز في كل طلب أو الاعتماد على متجه واحد للفقرات المركّبة |

> **متى لا تستخدم `Long-Context + KV Prefix-Cache`؟**
> لا تعتمد على السياق الطويل المخزّن في كاش `KV` عندما تتجاوز قاعدة المعرفة نقطة التعادل الاقتصادية (أو تتعدى `100K+` رمز لأسئلة محددة)، أو عندما تتغير الوثائق عدة مرات في الساعة فتُبطل ذاكرة `KV` وتدفع مضاعف الكتابة (`1.25x`) باستمرار، أو عندما تتطلب اللائحة عزل صلاحيات على مستوى الفقرة (`Row/Document-Level ACL`) لكل مستخدم على حدة (حيث يمنع اختلاف الصلاحيات مشاركة بادئة `KV` واحدة بين المستخدمين!).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CTX["Long Bilingual Corpus<br/>(10K - 400K Tokens)"] --> ROPE["1. RoPE Scaling Internals<br/>Std · PI · NTK · YaRN"]
    ROPE --> NIAH["2. Bilingual NIAH Profile<br/>U-Curve & Middle Recovery"]
    CTX --> COL["3. ColBERT MaxSim (PyTorch)<br/>Token-Level Late Interaction"]
    CTX --> TCO["4. KV Cache vs Hybrid RAG<br/>TCO ($/1K Q) & TTFT Break-Even"]
```

### 1. ترددات `RoPE` الأساسية وتدرج `YaRN` ومعامل حرارة الانتباه

$$\theta_i = b^{-2i/d}, \qquad r_i = \frac{L_{\text{train}}}{\lambda_i} = \frac{L_{\text{train}}\,\theta_i}{2\pi}, \qquad \gamma(r_i) = \operatorname{clip}\!\left(\frac{r_i - \beta_{\text{slow}}}{\beta_{\text{fast}} - \beta_{\text{slow}}},\; 0,\; 1\right)$$

$$\theta_i^{\text{YaRN}} = \bigl(1 - \gamma(r_i)\bigr)\frac{\theta_i}{s} + \gamma(r_i)\,\theta_i, \qquad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$

### 2. معامل التفاعل المتأخر `ColBERT MaxSim`

$$S_{\text{MaxSim}}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \left(\hat{q}_i^\top \hat{d}_j\right), \qquad \|\hat{q}_i\|_2 = \|\hat{d}_j\|_2 = 1$$

### 3. معادلة تعادل التكلفة بين `KV Prefix-Cache` و`Hybrid RAG`

$$h = \max\!\left(0,\; 1 - \frac{U_{\text{churn}} + \frac{60}{\text{TTL}_{\min}}}{\text{QPH}}\right), \qquad \text{Cost}_{\text{KV/1K}} = 1000 \cdot \frac{C}{10^6}\,P_{\text{in}}\!\left[(1 - h)m_w + h\,m_r\right]$$

حيث يمثل $C$ حجم الوثائق بالرموز، $h$ معدل إصابة الكاش الفعلي، $m_w = 1.25$ مضاعف الكتابة، و$m_r = 0.10$ مضاعف القراءة المخفّضة.

---

## 3. أعطال السياق الطويل والاسترجاع الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار التماسك عند تجاوز طول التدريب** | ارتفاع حاد في الحيرة (`Perplexity`) وتشتّت الانتباه عند `16K–32K` رمز | استخدام `Standard RoPE` أو `PI` ساذج يطمس الترددات العالية دون تصحيح الحرارة | اعتماد `YaRN` (`rope_type="yarn"`) مع معامل حرارة الانتباه والتحقق عبر `NIAH` |
| **2. اختفاء الحقائق المدفونة في وسط الوثيقة** | دقة `> 90%` في البداية والنهاية مقابل هبوط تحت `60%` عند عمق `50%` | ظاهرة `Lost in the Middle` في توزيع الانتباه الطويل | وضع المقاطع الأعلى صلة عند الأطراف (`Edges-First`) وتفعيل `YaRN` أو استخدام استرجاع موجّه |
| **3. خسارة الفقرات العربية متعددة القفزات في البحث الكثيف** | فوز فقرات إنشائية عامة تكرر كلمة الموضوع على فقرة تحمل الرقم أو المهلة الدقيقة | ضغط الفقرة كاملة في متجه متوسط واحد (`Mean Pooling`) يطمس الكلمات النادرة | استخدام `ColBERT MaxSim` متعدد المتجهات (أو دمجه في المرحلة الثانية من البحث الهجين `01/10`) |
| **4. تضخّم الفاتورة بسبب بطلان كاش `KV` المستمر** | انخفاض معدل إصابة الكاش تحت `50%` وارتفاع `TTFT` رغم تفعيل `Prefix Caching` | تغيّر الوثائق بسرعة أو إدراج معرّف مستخدم/توقيت متغير في بداية البادئة | تثبيت البادئة المشتركة تماماً والانتقال إلى `Hybrid RAG + ColBERT` عند تجاوز نقطة التعادل |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: انحراف انتروبيا الانتباه عبر استراتيجيات `RoPE`، ومنحنى `NIAH` العربي/الإنجليزي وتفوّق `ColBERT MaxSim`، ومنحنى تعادل `KV Prefix-Cache` مقابل `Hybrid RAG`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/long_context_rope_colbert_lab.py --out /tmp/sdc_t04_s12b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_long_context_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Su et al. (2021) — RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864) — الورقة التأسيسية للترميز الموضعي الدوراني المستخدم في `Llama` و`Qwen` و`DeepSeek`.
- [Chen et al. (2023) — Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) — دراسة الاستيفاء الموضعي الخطي وحدوده على الترددات العالية.
- [Peng et al. (ICLR 2024) — YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) — خوارزمية `YaRN` لتقسيم نطاقات التردد ومعامل حرارة الانتباه.
- [Liu et al. (TACL 2024) — Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — التقييم المنهجي لمنحنى تدهور الاسترجاع في منتصف السياق الطويل.
- [Khattab & Zaharia (SIGIR 2020) — ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction](https://arxiv.org/abs/2004.12832) — الورقة التأسيسية لبنية `ColBERT` ومعامل `MaxSim`.
- [Claude Platform Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — التسعير الفعلي ونوافذ `TTL` ومضاعفات الكتابة والقراءة لكاش البادئة.
- [vLLM Documentation — Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html) — تطبيق كاش بادئة `KV` على خوادم الاستدلال مفتوحة المصدر.

### شروحات فيديو مختارة (YouTube)
- [Vizuara — Rotary Positional Encodings (RoPE) Explained Visually](https://www.youtube.com/watch?v=a17DlNxkv2k) *(EN — شرح بصري وهندسي مبسّط لمصفوفات الدوران في `RoPE` وتمثيل المواضع النسبية)*.
- [LeevaExplains — ColBERT Explained: Late Interaction & MaxSim for Better Retrieval](https://www.youtube.com/watch?v=cTgnwpxodVY) *(EN — مقارنة بصرية واضحة بين التضمين أحادي المتجه والتفاعل المتأخر `ColBERT MaxSim`)*.
- [Leonardo Gonzalez — Late Interaction Retrieval: from ColBERT to Wholembed v3](https://www.youtube.com/watch?v=Jh_r9nDTDY8) *(EN — تعمّق هندسي في قيود المتجه الواحد وتكميم متجهات `ColBERT` للإنتاج)*.

---

[المحطة السابقة: ما بعد التدريب ومواءمة DPO وSimPO وORPO](../11b-post-training-sft-dpo-and-alignment/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md)
