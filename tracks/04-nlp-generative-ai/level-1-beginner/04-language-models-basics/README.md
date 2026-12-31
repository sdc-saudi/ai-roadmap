[المحطة السابقة: مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: مصنّف نصوص أو ملخص ذكي](../project-text-classifier-or-summarizer/README.md)

---

# المحطة 04 — `Language Models Basics` | أساسيات النماذج اللغوية (`Qwen2ForCausalLM` و`KV-Cache` و`BPB` و`Min-p`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/04-language-models-basics/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة باستخدام `Qwen2ForCausalLM` مدمج ومقطّع `Rust BPE` محلي بلا شبكة ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` خسارة الإزاحة السببية `Shift Loss` وتجميع التسلسلات مقابل هدر الحشو + `30 د` تطابق `KV-Cache` البتي عبر `use_cache=True` + `35 د` الإثبات الرياضي والتجريبي لمقياس `Bits-Per-Byte (BPB)` مقابل تضليل `Perplexity` عبر مقطّعين مختلفين + `40 د` استراتيجيات التوليد `Beam Search` و`Temperature` و`Top-k` و`Top-p` و`Min-p` وعقوبة التكرار وبوابة `pytest`) |
| **المتطلبات السابقة** | [`Probability & Info Theory`](../../../../00-station-zero/13-probability-statistics-and-info-theory/README.md) · [المحطة 03 — مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ngram_lm_sampling.py`](examples/ngram_lm_sampling.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_causal_lm_decoding_checkpoint.py`](tests/test_causal_lm_decoding_checkpoint.py) |
| **ملاحظة دمج منهجي** | دُمجت محطة هندسة الأوامر (`Prompting`) لتفادي التكرار داخل [المسار 01 — المحطة 03: تصميم الأوامر والمخرجات المهيكلة](../../../01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/README.md) |

---

## 1. المشكلة الهندسية والقرار المعماري

النماذج اللغوية السببية الحديثة (`Causal Language Models` مثل `Qwen2` و`Llama` و`ALLaM`) لا تعتمد على جداول احتمالات ثنائية بسيطة تنهار أمام أي **ثنائية كلمات غير مرصودة (`Unseen Bigram`)**، بل تتعلم توزيع الرمز التالي $P(x_t \mid x_{<t})$ عبر طبقات انتباه سببية (`Causal Self-Attention`) ومقطّع رموز فرعية (`ByteLevel BPE`). غير أن تشغيل هذه النماذج وفهمها هندسياً يتطلب إتقان ثلاث آليات حاسمة تغيب غالباً عن الشروحات التبسيطية:

1. **محاذاة خسارة الإزاحة السببية (`Shift Loss`) وتطابق `KV-Cache`:** في التدريب، يتنبأ المتجه الناتج عند الموضع $t$ بالرمز $t+1$ مع استبعاد رموز الحشو عبر `ignore_index=-100`؛ ولهذا يُستبدل الحشو المهدِر بآلية **تجميع التسلسلات المتراصة (`Sequence Packing`)**. أما في الاستدلال التوليدي، فيحفظ **`KV-Cache` (`use_cache=True`)** مصفوفات المفاتيح والقيم للرموز السابقة فيحقق **تطابقاً رقمياً تاماً (`max_abs_diff < 1e-5`)** مع التمرير الكامل مع خفض الكلفة من $O(T^2)$ إلى $O(T)$ لكل رمز جديد.
2. **لماذا يُضلّلك `Perplexity` الخام مقارنةً بمقياس `Bits-Per-Byte (BPB)`؟** إذا قيّمت النص العربي-الإنجليزي نفسه بمقطّعين (`vocab=160` مقابل `vocab=420`)، فإن المقطّع الأصغر يجزّئ النص إلى عدد رموز أكبر بكثير ($T_{\text{small}} > T_{\text{large}}$)، فتُقسَم الخسارة الكلية على مقام أكبر ويظهر **`Perplexity` منخفضاً بشكل مضلّل**! أما **`BPB`** فيقسم الخسارة الكلية على عدد **بايتات `UTF-8` الخام** للنص، فيقارن النماذج بعدالة تامة مهما اختلف مقطّع كل نموذج.
3. **ضبط معاملات التوليد (`Decoding Parameters`) واستراتيجية `Min-p`:** لا يقتصر الاختيار على `Greedy` و`Temperature` و`Top-k` و`Top-p`، بل أثبتت **`Min-p` (`Nguyen et al. 2025`)** تفوقاً عملياً عند درجات الحرارة المرتفعة؛ لأنها تقصّ كل رمز يقل احتماله عن $p_{\min}\cdot\max_j p_j$، فتحافظ على حسم النموذج عندما يكون واثقاً وتوسّع الخيارات تلقائياً عندما يكون متردداً، إلى جانب **البحث الشعاعي (`Beam Search`) مع تطبيع الطول** و**عقوبة التكرار (`Repetition Penalty`)**.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **استخراج `JSON` مهيكل أو تصنيف أو كتابة كود** | **`Greedy` أو `Temperature = 0.0–0.2` مع `use_cache=True`** | أضف `Structured Outputs` المقيّدة بالقواعد النحوية عند الحاجة الصارمة لمخطط `Schema` | ترك `Temperature >= 0.8` في استدعاءات `JSON` أو الأدوات |
| **المحادثة والكتابة المتنوعة عالية الجودة** | **`Min-p` (`0.05–0.10`) مع `Temperature = 0.7–1.2` + عقوبة تكرار خفيفة (`1.05–1.15`)** | استخدم `Top-p = 0.90` في مزودات `API` التي لا تعرض معامل `min_p` بعد | رفع `Temperature > 1.2` مع `Top-p` وحده مما يسرّب ذيل رموز عشوائي عند الثقة العالية |
| **الترجمة الآلية والتلخيص المقيّد بنص** | **`Beam Search` (`beam_width = 3–5`) مع تطبيع الطول ($\alpha \approx 0.7$)** | استخدم `Greedy` أو `Low-T Sampling` عند أولوية زمن الاستجابة اللحظي | استخدام `Beam Search` بلا تطبيع طول ($\alpha = 0$) لأنه يفضّل الجمل القصيرة المبتورة |
| **مقارنة جودة نموذجين لغويين بمقطّعين مختلفين** | **`Bits-Per-Byte (BPB)` على مجموعة اختبار `UTF-8` موحدة** | استخدم `Perplexity` فقط لمقارنة حقبتين أو نقطتي فحص لنفس المقطّع بالضبط | التفاخر بتفوق نموذج على آخر بناءً على `Perplexity` الخام مع اختلاف حجم القاموس |

> **متى لا تقارن النماذج بمقياس `Perplexity` الخام؟**
> 1. **عند اختلاف المقطّع أو حجم القاموس (`Tokenizer Mismatch`):** كما يثبت هذا المختبر عملياً، تقطيع نفس النص إلى رموز أصغر (`vocab=160`) يخفض `Perplexity` للرمز الواحد اصطناعياً حتى لو كانت الخسارة الكلية للمعلومة متساوية تماماً!
> 2. **بين لغات متفاوتة في معدل التجزئة (مثل العربية ضد الإنجليزية):** تقسيم الكلمة العربية إلى 3–4 رموز فرعية يغيّر مقياس `PPL` للرمز الواحد؛ وحده **`BPB`** يقيس عدد البتات اللازمة لضغط كل بايت `UTF-8` فعلي.
> 3. **عند تقييم الفائدة الحوارية أو الالتزام بالتعليمات:** قد يمتلك نموذج مضبوط بالتعليمات (`Instruct / DPO`) قيمة `PPL` أعلى قليلاً على نصوص ويكيبيديا من النموذج الأساسي، لكنه يتفوق عليه بفارق كبير في اختبارات المهام والمواءمة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CORP["Bilingual Corpus<br/>(Arabic + English)"] --> BPE["Local Rust ByteLevel BPE<br/>(vocab=160 vs vocab=420)"]
    BPE --> QWEN["Offline Qwen2ForCausalLM<br/>(GQA 4Q/2KV · Shift Loss -100)"]
    QWEN --> KV["KV-Cache Audit<br/>(use_cache=True max_diff < 1e-5)"]
    QWEN --> BPB["Fair Evaluation<br/>(Token PPL vs UTF-8 BPB)"]
    QWEN --> DEC["Decoding Suite<br/>(Greedy · Beam · Temp · Top-k/p · Min-p · RepPenalty)"]
```

### 1. قاعدة السلسلة الانحدارية وخسارة الإزاحة السببية (`Causal Shift Loss`)

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_{<t}), \qquad \mathcal{L}_{\text{shift}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \log P_\theta(x_{t+1} \mid x_{\le t})$$

حيث تستثني المجموعة $\mathcal{M}$ جميع مواضع الحشو ذات التسمية `ignore_index = -100`.

### 2. المقياس العادل `Bits-Per-Byte (BPB)` مقابل `Perplexity` التابع للمقطّع

$$\text{PPL}_{\text{tok}} = \exp\!\left(\frac{\text{NLL}_{\text{total}}}{T}\right), \qquad \text{BPB} = \frac{\text{NLL}_{\text{total}}}{N_{\text{bytes}}\,\ln 2}$$

### 3. دعم القصّ الديناميكي في `Min-p` وتطبيع الطول في `Beam Search`

$$\mathcal{V}_{\min\text{-}p} = \left\{i \in \mathcal{V} : p_i \ge p_{\min}\cdot\max_{j \in \mathcal{V}} p_j\right\}, \qquad \text{Score}_{\text{beam}}(y) = \frac{\sum_{t=1}^{L} \log P_\theta(y_t \mid y_{<t})}{L^{\alpha}}$$

---

## 3. أعطال النماذج اللغوية والتوليد الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان الإزاحة أو قناع `-100` في خسارة التدريب** | هبوط فوري وهمي للخسارة نحو `0.0` ثم توليد هراء تام | مقارنة `logits[:, t]` مع `labels[:, t]` بدلاً من `t+1` أو احتساب خسارة `<pad>` | التحقق الآلي من `shift_logits = logits[..., :-1, :]` و`ignore_index=-100` |
| **2. مقارنة `Perplexity` بين مقطّعين مختلفين** | يبدو المقطّع ذو القاموس الأصغر "أفضل" برقم `PPL` أقل رغم تساوي أو سوء الضغط | اختلاف عدد الرموز $T$ في المقام بين المقطّعين | اعتماد `Bits-Per-Byte (BPB)` على بايتات `UTF-8` الموحدة |
| **3. تسرّب ذيل عشوائي عند رفع `Temperature`** | ظهور رموز غريبة أو كلمات خارج اللغة رغم وضوح السياق | `Top-p` يظل يجمع ذيل التوزيع حتى يصل إلى `0.90` عند التسطيح | استخدام **`Min-p`** لقص كل رمز يقل عن نسبة من أعلى احتمال $p_{\max}$ |
| **4. حلقات تكرار لا نهائية في التوليد الجشع** | تكرار نفس العبارة إلى حد `max_new_tokens` | التغذية الذاتية لاحتمالات `Greedy` العالية | تطبيق **عقوبة التكرار (`Repetition Penalty`)** مع `Min-p` أو `Beam Search` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنى خسارة تدريب `Qwen2ForCausalLM` مع تطابق `KV-Cache` (`max_abs_diff < 1e-5`)، وإثبات تضليل `Perplexity` عبر `vocab=160` ضد `vocab=420` مقابل عدالة `BPB`، ومقارنة عدد الرموز المرشحة بين `Top-p` و`Min-p` تحت السياق الواثق مقابل المتردد، ومنحنى الانتروبي عبر درجات الحرارة مع أثر عقوبة التكرار، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/ngram_lm_sampling.py --out /tmp/sdc_t04_s04.png
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_causal_lm_decoding_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hugging Face — How to Generate Text (Greedy, Beam Search, Top-k, Top-p)](https://huggingface.co/blog/how-to-generate) — الدليل البصري والبرمجي القياسي لاستراتيجيات التوليد السببي.
- [Hugging Face Transformers — Text Generation Strategies](https://huggingface.co/docs/transformers/generation_strategies) — التوثيق الرسمي لمعاملات التوليد و`KV-Cache` وتطبيع الطول.
- [Hugging Face Transformers — Qwen2 Model Documentation](https://huggingface.co/docs/transformers/model_doc/qwen2) — مرجع إعداد `Qwen2Config` و`Qwen2ForCausalLM` والانتباه بمجموعات الاستعلام (`GQA`).
- [Holtzman et al. (ICLR 2020) — The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — الورقة التأسيسية لتشخيص التكرار التوليدي وتقديم `Nucleus Top-p`.
- [Nguyen et al. (ICLR 2025) — Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082) — ورقة `Min-p` التي تثبت تفوق القصّ النسبي في حفظ التماسك عند درجات الحرارة المرتفعة.
- [Sebastian Raschka — LLMs from Scratch (GitHub)](https://github.com/rasbt/LLMs-from-scratch) — تنفيذ عملي مفتوح المصدر لبناء النماذج اللغوية السببية والتوليد خطوة بخطوة.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building makemore (Language Modeling)](https://www.youtube.com/watch?v=PaCmpygFfXo) *(EN — الانتقال التطبيقي من النماذج الاحتمالية إلى النمذجة اللغوية العصبية)*.
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN — تشريح شامل لكيفية عمل النماذج اللغوية الكبيرة وتنبؤها بالرمز التالي)*.
- [Hugging Face — What is perplexity?](https://www.youtube.com/watch?v=NURcDHhYe98) *(EN — شرح رسمي مركز لمفهوم `Perplexity` وحدود تفسيره في النماذج اللغوية)*.
- [Skills Pragati — LLM Decoding: Greedy, Beam Search, Temperature, Top-K & Top-P](https://www.youtube.com/watch?v=zGbVv2KNpSM) *(EN — مقارنة عملية شاملة لمعاملات التوليد والبحث الشعاعي والقصّ الاحتمالي)*.

---

[المحطة السابقة: مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: مصنّف نصوص أو ملخص ذكي](../project-text-classifier-or-summarizer/README.md)
