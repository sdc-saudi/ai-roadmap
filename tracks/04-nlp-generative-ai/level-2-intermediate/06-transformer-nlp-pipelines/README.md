[المحطة السابقة: أساسيات النماذج اللغوية](../../level-1-beginner/04-language-models-basics/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استخراج الكيانات والتصنيف والتلخيص](../07-ner-classification-and-summarization/README.md)

---

# المحطة 06 — `Transformer NLP Pipelines` | خطوط معالجة اللغة بالمُشفّرات ثنائية الاتجاه (`BERT` و`ModernBERT` و`QA Span` و`Dynamic Bucketing`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/06-transformer-nlp-pipelines/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` متوافق مع `T4 GPU` و`CPU` حتمي بلا شبكة باستخدام رؤوس `Hugging Face transformers` ومقطّع `Rust WordPiece` محلي ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` رؤوس المهام الثنائية الاتجاه `MLM` و`Sequence Classification` و`ModernBERT` مقابل `AraBERT` + `35 د` فكّ نطاقات الأسئلة والأجوبة الاستخراجية مع حجب النطاقات المستحيلة عبر `offset_mapping` + `35 د` المفاضلة بين `Cross-Encoder` و`Bi-Encoder` وتدقيق ثبات قناع الحشو (`Padding Mask`) + `35 د` التجميع الديناميكي المرتّب بالطول `Dynamic Bucketing` والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المستوى المبتدئ — المحطات `01`–`04` والمشروع الختامي](../../level-1-beginner/README.md) · للاشتقاق الداخلي لمصفوفات الانتباه `Q/K/V` راجع [المسار 03 — المحطة 09: الانتباه والمحولات](../../../03-deep-learning/level-2-intermediate/09-attention-and-transformers/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/transformer_pipeline_sim.py`](examples/transformer_pipeline_sim.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_transformer_pipelines_checkpoint.py`](tests/test_transformer_pipelines_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

بينما يغطي [المسار 03 — المحطة 09](../../../03-deep-learning/level-2-intermediate/09-attention-and-transformers/README.md) البناء الداخلي لآلية الانتباه الذاتي ومصفوفات `Q/K/V`، تركّز هذه المحطة مباشرةً على **هندسة خطوط المُشفّرات ثنائية الاتجاه في `Hugging Face transformers`** (`Bidirectional Encoder Task Heads`) وتشغيلها بكفاءة إنتاجية عالية:

1. **معمارية `ModernBERT` (2025–2026) مقابل `BERT` و`AraBERT` و`CAMeLBERT`:** عانت المُشفّرات الكلاسيكية من سقف سياق ضيق (`512` رمزاً عبر ترميز موضعي مطلق متعلّم)، ومن انتباه عالمي كثيف $O(L^2)$ في كل طبقة، ومن إهدار حسابات `GPU` على رموز الحشو `[PAD]`. أمّا **`ModernBERT`** فاستبدل ذلك بترميز **`RoPE`** حتى `8192` رمزاً، وتناوب **انتباه محلي بنافذة منزلقة (`128` رمزاً) مع انتباه عالمي كل ثالث طبقة**، وتقنية **إلغاء الحشو (`Unpadding`)** عبر `FlashAttention` لتخفيض هدر الحشو إلى `0%`. وفي النصوص العربية المتخصصة تظل نماذج **`AraBERT`** و**`CAMeLBERT`** و**`MARBERT`** خطوط أساس عالية الدقة للوثائق القصيرة والمتوسطة.
2. **حجب النطاقات المستحيلة في رأس الاستخراج (`Extractive QA Span Head`):** يُخرج `BertForQuestionAnswering` متجهين منفصلين هما `start_logits` و`end_logits`. أخذ `argmax` مستقلاً لكل متجه يقع في خطأين إنتاجيين قاتلين: انتخاب موضع نهاية قبل البداية ($e < s$)، أو تسرب الإجابة إلى رموز السؤال أو `[CLS]` و`[SEP]`. الحل الهندسي هو حساب مصفوفة الاحتمال اللوغاريتمي المشتركة $S[s,e]$ بعد ضبط كل موضع غير صالح أو خارج حدود السياق أو يتجاوز `max_answer_len` إلى $-\infty$، ثم استخراج النص الحرفي الدقيق عبر `offset_mapping`.
3. **المفاضلة بين `Cross-Encoder` و`Bi-Encoder` وتجميع الدفعات المرتّب بالطول (`Length-Sorted Dynamic Bucketing`):** يفصل **`Bi-Encoder`** ترميز الاستعلام والوثيقة مع تجميع متوسط مقنّع (`Masked Mean Pooling`) ليحقق سرعة بحث بملايين الوثائق عبر `ANN`، بينما يدمج **`Cross-Encoder`** النصين في تمرير واحد `[CLS] Q [SEP] D [SEP]` لتحقيق أعلى دقة في إعادة الترتيب (`Reranking`). وفي الاستدلال بالدفعات، يرفع الحشو الساذج إلى أقصى طول عالمي نسبة رموز `[PAD]` فوق `45%`، بينما يخفض **التجميع المرتّب بالطول** هدر الحشو والعمليات التربيعية $O(B L^2)$ بأكثر من النصف مع **تطابق رقمي كامل (`max_abs_diff < 1e-4`)** بعد إعادة الترتيب الأصلي.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تصنيف وتوجيه وإعادة ترتيب نصوص إنجليزية أو متعددة اللغات حتى `8k` رمز** | **`ModernBERT` مع `FlashAttention Unpadding`** | استخدم `AraBERTv2` أو `CAMeLBERT` أو `MARBERTv2` للوثائق العربية القصيرة (`<= 512` رمزاً) واللهجات المحلية | الاعتماد على `BERT-base` القديم بسقف `512` رمزاً على عقود وتقارير طويلة |
| **الاسترجاع الواسع ضد إعادة الترتيب الدقيق** | **`Bi-Encoder` للاستدعاء السريع (`Top-100`) يليه `Cross-Encoder` لإعادة الترتيب (`Top-5`)** | اكتفِ باستخدام `Cross-Encoder` مباشرةً فقط عندما يكون عدد المرشحين قليلاً جداً (`< 20` وثيقة) | تمرير آلاف الوثائق مباشرةً عبر `Cross-Encoder` في زمن الاستجابة اللحظي |
| **استدلال الدفعات على نصوص متفاوتة الطول (`CPU` أو `GPU` بلا `FlashAttention`)** | **`Length-Sorted Dynamic Bucketing` + إعادة ترتيب الفهارس الأصلية** | استخدم **`Unpadding` (`varlen`)** متى ما توافرت نواة `FlashAttention` على بطاقة حديثة | حشو كل دفعة إلى أقصى طول عالمي (`padding="max_length"`) أو تجاهل قناع الحشو (`Padding Mask`) |
| **استخراج إجابة حرفية موثّقة بموقعها داخل المستند** | **`BertForQuestionAnswering` / `ModernBERT QA` مع قناع النطاقات المستحيلة و`offset_mapping`** | انتقل إلى نموذج توليدي مع `RAG` عند الحاجة لصياغة استنتاجية تجمع أكثر من فقرة | أخذ `argmax(start)` و`argmax(end)` بلا قناع سياق أو دون فحص $s \le e$ |

> **متى يتفوق مُشفّر ثنائي الاتجاه (`ModernBERT`/`AraBERT`) على LLM توليدي ضخم؟**
> 1. **الكمون والتكلفة تحت ضغط حركة عالية:** يُعالج مُشفّر بحجم `150M` معامل آلاف المستندات في الثانية بتكلفة تقل بمرتبتين عشريتين عن استدعاء نموذج توليدي بحجم `70B`، وبكمون حتمي أقل من `15 ms`.
> 2. **الاستخراج الحرفي والتصنيف وإعادة الترتيب (`Extractive QA` و`Classification` و`Reranking`):** رؤية السياق الأيمن والأيسر معاً في كل طبقة تمنح المُشفّر تمثيلات دلالية مصقولة وبلا هلوسة صياغية، مع إرجاع موقع حرفي مضمون عبر `offset_mapping`.
> 3. **بيانات خاصة أو خاضعة لحوكمة محلية صارمة:** يسهل تدريب `AraBERT` أو `ModernBERT` داخل مركز بيانات محلي على بطاقة `T4` واحدة خلال دقائق، بينما يظل النموذج التوليدي الخيار الأفضل للتلخيص الإبداعي والاستدلال الحر متعدد الخطوات.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    TXT["Bilingual Arabic/EN<br/>Variable-Length Batch"] --> SORT["Length-Sorted<br/>Dynamic Bucketing"]
    SORT --> WP["Local Rust WordPiece<br/>(input_ids + attention_mask + offsets)"]
    WP --> ENC["Bidirectional Encoder<br/>(BERT / ModernBERT RoPE + Unpadding)"]
    ENC --> MLM["MLM Head<br/>(Loss on [MASK] only, -100 elsewhere)"]
    ENC --> QA["QA Span Head<br/>(Masked S[s, e], s <= e, ctx only)"]
    ENC --> CLS["Bi-Encoder Mean Pool<br/>vs Cross-Encoder Joint Score"]
```

### 1. دالة خسارة النمذجة اللغوية المقنّعة (`Masked Language Modeling`)

$$\mathcal{L}_{\text{MLM}}(\theta) = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log P_\theta\!\left(x_i \mid x_{\setminus \mathcal{M}}\right)$$

حيث تضم $\mathcal{M}$ مواضع `[MASK]` فقط، وتُضبط جميع المواضع الأخرى على `ignore_index = -100`.

### 2. فكّ نطاق الاستخراج المشترك مع حجب النطاقات المستحيلة (`Extractive QA`)

$$P(s, e) = P_{\text{start}}(s)\,P_{\text{end}}(e)\,\mathbb{I}\!\left[s \le e\right]\,\mathbb{I}\!\left[e - s + 1 \le L_{\max}\right]\,\mathbb{I}\!\left[m_s = m_e = 1\right]$$

$$(s^*, e^*) = \arg\max_{(s, e)} \Bigl(\log P_{\text{start}}(s) + \log P_{\text{end}}(e) + \mathcal{M}_{\text{valid}}(s, e)\Bigr)$$

حيث تساوي $\mathcal{M}_{\text{valid}}(s, e)$ صفراً للنطاقات الصالحة داخل السياق، و$-\infty$ لكل نطاق مقلوب ($e < s$) أو متسرب إلى رموز الاستعلام والحشو.

### 3. نسبة هدر رموز الحشو وتكلفة الانتباه التربيعية في الدفعات

$$\rho_{\text{pad}} = 1 - \frac{\sum_{i=1}^{N} L_i}{\sum_{b=1}^{B} |b| \cdot L_{\max}^{(b)}}, \qquad \text{FLOPs}_{\text{attn}} \propto \sum_{b=1}^{B} |b| \cdot \left(L_{\max}^{(b)}\right)^2$$

---

## 3. أعطال خطوط المُشفّرات الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان قناع الحشو (`Padding Mask`) عند `Mean Pooling`** | تغيّر متجه التضمين لنفس الجملة بمقدار `> 0.1` بمجرد تغيير طول أطول جملة في الدفعة | إدخال متجهات `[PAD]` في المتوسط وفي أوزان الانتباه | تمرير `attention_mask` للمُشفّر وتطبيق `masked_mean_pool` بدقة ثبات `< 1e-5` |
| **2. أخذ `argmax` مستقل لبداية ونهاية الإجابة في `QA`** | إرجاع سلسلة فارغة أو جزء من نص السؤال كإجابة | اختيار $e < s$ أو وقوع الذروة على `[CLS]` أو رموز الاستعلام | بناء مصفوفة $S[s,e]$ المقنّعة بالقيمة $-\infty$ وفكّ النص عبر `offset_mapping` |
| **3. حشو الدفعة بأقصى طول عالمي ثابت (`padding="max_length"`)** | ارتفاع زمن الاستجابة وإهدار `45%–70%` من عمليات `GPU` على `[PAD]` | معالجة الجمل القصيرة (`6` رموز) داخل مصفوفة بطول `512` | تطبيق `Length-Sorted Dynamic Bucketing` أو `ModernBERT Unpadding` |
| **4. تجاهل إعادة الترتيب بعد الفرز بالطول** | انعكاس تسميات التنبؤ على الطلبات غير الصحيحة في الواجهة | إرجاع مخرجات الدفعات المرتّبة دون عكس فهرس الفرز (`unsort`) | حفظ `sorted_indices` وإرجاع كل نتيجة إلى موضعها الأصلي مع اختبار تطابق `< 1e-4` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: خريطة حرارة مصفوفة النطاقات المقنّعة $S[s,e]$ في `BertForQuestionAnswering`، ومقارنة نسبة هدر الحشو وعمليات الانتباه وزمن التنفيذ الحقيقي بين الحشو الساذج والتجميع الديناميكي المرتّب بالطول وإلغاء الحشو في `ModernBERT`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/transformer_pipeline_sim.py --out /tmp/sdc_t04_s06.png
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_transformer_pipelines_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hugging Face LLM Course — How Transformers Work](https://huggingface.co/learn/llm-course/chapter1/3) — شرح عملي لمهام المُشفّرات وخطوط المعالجة في `transformers`.
- [Hugging Face Blog — Finally a Replacement for BERT: Introducing ModernBERT](https://huggingface.co/blog/modernbert) — استعراض هندسي تفصيلي لمعمارية `RoPE` و`Unpadding` والانتباه المحلي والعالمي المتناوب.
- [Warner et al. (2024) — Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/abs/2412.13663) — الورقة البحثية الرسمية لمعمارية `ModernBERT`.
- [Hugging Face Transformers — ModernBERT Documentation](https://huggingface.co/docs/transformers/model_doc/modernbert) — التوثيق البرمجي الرسمي لنماذج `ModernBERT` ورؤوس المهام الخاصة بها.
- [Hugging Face Transformers — BERT Model Documentation](https://huggingface.co/docs/transformers/model_doc/bert) — مرجع إعداد `BertForMaskedLM` و`BertForQuestionAnswering` و`BertForSequenceClassification`.
- [Antoun et al. (2020) — AraBERT: Transformer-based Model for Arabic Language Understanding](https://arxiv.org/abs/2003.00104) — الورقة المرجعية لنموذج `AraBERT` في فهم اللغة العربية.
- [Jay Alammar — The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — الشرح البصري المرجعي لمعمارية المُشفّر والانتباه الذاتي.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Transformers, the Tech Behind LLMs (Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(EN — تشريح بصري عميق لبنية المحولات وتمثيل الرموز السياقي)*.
- [Prof. Ryan Ahmed — Hugging Face Tutorial for Beginners](https://www.youtube.com/watch?v=3xLTD5wSBEs) *(EN — بناء وتشغيل خطوط معالجة اللغة العملية باستخدام مكتبة `Hugging Face`)*.

---

[المحطة السابقة: أساسيات النماذج اللغوية](../../level-1-beginner/04-language-models-basics/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استخراج الكيانات والتصنيف والتلخيص](../07-ner-classification-and-summarization/README.md)
