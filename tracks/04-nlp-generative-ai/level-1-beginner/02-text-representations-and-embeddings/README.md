[المحطة السابقة: معالجة العربية وتقطيع اللهجات والمقاييس](../01b-arabic-nlp-tokenization-and-benchmarks/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md)

---

# المحطة 02 — `Text Representations and Embeddings` | تمثيلات النصوص والتضمينات (`TF-IDF` و`Monroe Log-Odds` و`BertModel`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/02-text-representations-and-embeddings/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة باستخدام `BertConfig` مدمج بلا شبكة ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` مفاضلة `TF-IDF (char+word)` ضد التمثيلات السياقية + `35 د` خط الأساس المعايَر مع `Monroe Log-Odds` على اللهجات العربية + `35 د` تمييز المشترك اللفظي عبر `BertModel` وإثبات تجميع `Attention-Masked Mean Pooling` + `25 د` فحص عدم التناحي وتقليص `Matryoshka` وبوابة `pytest`) |
| **المتطلبات السابقة** | [`Linear Algebra`](../../../../00-station-zero/11-linear-algebra-for-ai/README.md) · [المحطة 01b — معالجة العربية وتقطيع اللهجات والمقاييس](../01b-arabic-nlp-tokenization-and-benchmarks/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tfidf_and_embeddings_search.py`](examples/tfidf_and_embeddings_search.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_text_representations_checkpoint.py`](tests/test_text_representations_checkpoint.py) |
| **توسّع إنتاجي مرتبط** | [المسار 01 — المحطة 06: التضمينات والبحث الدلالي الإنتاجي بقواعد المتجهات](../../../01-ai-engineering/level-2-intermediate/06-embeddings-and-semantic-search/README.md) |

---

## 1. المشكلة الهندسية والقرار المعماري

تحويل النصوص إلى متجهات رقمية ليس خطوة واحدة متكافئة في كل التطبيقات. في الأنظمة الواقعية العربية والإنجليزية، تتنافس مدرستان رئيسيتان: **التمثيلات المتناثرة عالية التفسير (`Sparse TF-IDF` مع مقاطع الحروف والكلمات و`Monroe Log-Odds`)** مقابل **التمثيلات السياقية الكثيفة (`Contextual Transformer Embeddings` مثل `BERT`)**. كثير من المشاريع تقفز مباشرة إلى نموذج `Transformer` مكلف دون بناء خط أساس متناثر قوي، أو ترتكب أخطاء هندسية صامتة عند استخراج التضمينات السياقية مثل **إهمال قناع الانتباه (`Attention Mask`) أثناء التجميع** أو تجاهل **ظاهرة عدم التناحي (`Anisotropy`)**.

ينفّذ هذا المختبر ثلاث تجارب كمية حقيقية قابلة للتحقق دون أي إسقاط عشوائي وهمي:
- **خط الأساس المتناثر القوي + `Monroe Log-Odds`:** مقارنة `TfidfVectorizer` بالكلمات فقط ضد دمج **مقاطع الحروف (`char_wb 3–5`) مع الكلمات (`word 1–2`)** ومعايرة مصنّف خطي (`CalibratedClassifierCV` + `LogisticRegression`) على نصوص عربية (فصحى مع تصاريف صرفية ولهجة سعودية/خليجية) وإنجليزية؛ مع إثبات قفزة حادة في `Macro-F1` تتجاوز `+0.40` بفضل التقاط الجذور العربية عبر المقاطع الحرفية، وإبراز الكلمات الأكثر تمييزاً لكل فئة عبر **نسبة الأرجحية اللوغاريتمية لمونرو (`Monroe Log-Odds`)** بقبلي `Dirichlet` معلوماتي.
- **التمثيل الثابت مقابل السياقي في `transformers.BertModel`:** تشغيل نموذج `BertModel` فعلي مهيأ محلياً من `BertConfig` مدمج (`hidden_size=48`، طبقتان، 4 رؤوس انتباه، صفر اتصال شبكي) مع مقطّع `Rust WordPiece` محلي لإثبات انهيار التمثيل الثابت على المشترك اللفظي العربي (**`عين`** بمعنى عضو الإبصار مقابل نبع الماء، و**`ذهب`** بمعنى المعدن النفيس مقابل الفعل الماضي) بتشابه `cos = 1.0000`، بينما تفصل الحالات المخفية السياقية المعنيين بوضوح.
- **تجميع المتوسط المقنّع بقناع الانتباه + عدم التناحي + معاينة `Matryoshka`:** إثبات كمي بأن التجميع غير المقنّع ينحرف فور إضافة `12` رمز `<PAD>` (`max_abs_diff > 0.20`)، بينما يظل التجميع المقنّع بقناع الانتباه ثابتاً بتياً (`max_abs_diff < 1e-6`)؛ يلي ذلك قياس **عدم التناحي (`Anisotropy`)** قبل التوسيط المركزي وبعده (حدس `All-but-the-Top`) ومعاينة تقليص الأبعاد المتداخل **`Matryoshka` (`d = 48 -> 24 -> 12`)**.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تصنيف تذاكر العملاء أو التوجيه السريع (`Routing`) بزمن `< 2 ms`** | **`TfidfVectorizer` مزدوج (`char_wb 3–5` + `word 1–2`) + `LogisticRegression` معايَر (`CalibratedClassifierCV`)** | انتقل إلى مشفّر عصبي (`CAMeLBERT` أو `BGE-M3`) إذا تطلّبت المهمة فهماً سياقياً عميقاً للنفي أو التهكم | الاكتفاء بطريقة `word-only TF-IDF` على العربية لأن اللواصق والجموع تدمّر التطابق اللفظي |
| **استخراج تضمين جملة من نموذج `Encoder` (`BERT` / `RoBERTa`)** | **`Attention-Masked Mean Pooling` متبوعاً بتطبيع `L2`** | استخدم متجه `[CLS]` فقط إذا دُرّب النموذج صراحةً بالتعلّم التبايني على `[CLS]` (مثل بعض نماذج `BGE`) | أخذ `last_hidden_state.mean(dim=1)` دون ضربه في `attention_mask` داخل دفعات متفاوتة الطول |
| **تخزين ملايين التضمينات في قواعد المتجهات الإنتاجية** | **نماذج مدعومة بتدريب `Matryoshka` (`MRL`) مع تقليص الأبعاد (`256`–`512`) والانتقال للبحث الهجين في [المسار 01 / المحطة 06](../../../01-ai-engineering/level-2-intermediate/06-embeddings-and-semantic-search/README.md)** | احتفظ بالبُعد الكامل فقط للمجموعات الصغيرة أو لمرحلة إعادة الترتيب (`Reranking`) | قص أبعاد نموذج غير مدرّب بطريقة `Matryoshka` عشوائياً دون قياس استدعاء الاسترجاع |

> **متى يتفوق `TF-IDF (char+word)` + نموذج خطي على `Transformer` مكلف؟**
> 1. **المجالات الغنية بالمصطلحات والرموز (`SKUs` ورموز الأخطاء وأرقام السياسات):** تحفظ المتجهات المتناثرة المطابقة الدقيقة للمصطلحات النادرة التي يطمسها التمثيل الكثيف أحياناً.
> 2. **البيانات العربية المصنّفة محدودة الحجم (`500`–`10,000` مثال) مع تنوع صرفي ولهجي:** يلتقط `char_wb (3–5)` الجذور واللواصق بفعالية عالية دون خطر فرط التخصيص (`Overfitting`) الذي يصيب ضبط `Transformer` كبير على بيانات قليلة.
> 3. **قيود زمن الاستجابة والتكلفة والتفسيرية:** يعمل المصنّف الخطي على `CPU` في أقل من ملي ثانية، ويكشف لك `Monroe Log-Odds` والأوزان الخطية بالضبط لماذا اختار النموذج هذه الفئة، ما يسهّل التدقيق والامتثال.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    TXT["Bilingual Text<br/>(MSA · Saudi/Gulf · English)"] --> SP["Sparse Pipeline<br/>(Word 1-2 + Char 3-5 TF-IDF + Monroe Log-Odds)"]
    TXT --> CTX["Offline BertModel<br/>(Rust WordPiece + Compact BertConfig)"]
    SP --> CLF["Calibrated Linear Baseline<br/>(Fast CPU + Interpretable z-scores)"]
    CTX --> POOL["Attention-Masked Mean Pooling<br/>(Pad-Invariant Sentence Vector)"]
    POOL --> GEO["Geometry Audit<br/>(Homographs · Mean-Centering Anisotropy · Matryoshka)"]
```

### 1. وزن `TF-IDF` اللوغاريتمي الفرعي (`Sublinear TF-IDF`)

$$\text{tf-idf}(t, d) = \bigl(1 + \log f_{t,d}\bigr)\cdot\left(\log\frac{N + 1}{\text{df}_t + 1} + 1\right)$$

### 2. نسبة الأرجحية اللوغاريتمية لمونرو (`Monroe Log-Odds`) بقبلي `Dirichlet` معلوماتي

لإبراز الكلمات المميزة للفئة $i$ مقابل بقية الفئات $j$ دون أن تهيمن الكلمات النادرة جداً (التي تظهر مرة واحدة) أو الكلمات شديدة الشيوع:

$$\hat{\delta}_w^{(i-j)} = \log\frac{y_w^{(i)} + \alpha_w}{n^{(i)} + \alpha_0 - y_w^{(i)} - \alpha_w} - \log\frac{y_w^{(j)} + \alpha_w}{n^{(j)} + \alpha_0 - y_w^{(j)} - \alpha_w}, \qquad z_w = \frac{\hat{\delta}_w^{(i-j)}}{\sqrt{\frac{1}{y_w^{(i)} + \alpha_w} + \frac{1}{y_w^{(j)} + \alpha_w}}}$$

### 3. تجميع المتوسط المقنّع بقناع الانتباه (`Attention-Masked Mean Pooling`)

لضمان ثبات تضمين الجملة تماماً بغض النظر عن عدد رموز `<PAD>` المضافة لمحاذاة الدفعة (`Batch Padding`):

$$\mathbf{e} = \frac{\sum_{t=1}^{T} m_t\,\mathbf{h}_t}{\sum_{t=1}^{T} m_t}, \qquad m_t \in \{0, 1\}$$

### 4. مقياس عدم التناحي (`Cosine Anisotropy`) والتوسيط المركزي

تقيس متوسطات التشابه الجيبي بين أزواج جمل عشوائية مدى تكدّس التمثيلات داخل مخروط ضيق في الفضاء الشعاعي؛ ويزيل التوسيط المركزي $\tilde{\mathbf{e}}_k = \mathbf{e}_k - \bar{\mathbf{e}}$ هذا الاتجاه المشترك فيعيد توزيع الزوايا حول الصفر:

$$\bar{c} = \frac{2}{M(M - 1)}\sum_{1 \le a < b \le M} \cos(\mathbf{e}_a, \mathbf{e}_b)$$

---

## 3. أعطال التمثيلات النصية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تلوث التضمينات برموز `<PAD>`** | تغيّر متجه الجملة ذاتها باختلاف طول الجمل المجاورة لها في الدفعة | استخدام `last_hidden_state.mean(dim=1)` دون إخفاء مواقع الحشو | تطبيق `attention_masked_mean_pool()` والتحقق باختبار `max_abs_diff < 1e-6` |
| **2. تكدّس التضمينات في مخروط ضيق (`Anisotropy`)** | تشابه `cosine > 0.85` حتى بين جمل غير مترابطة إطلاقاً | سيطرة اتجاه متوسط مشترك على الطبقات العليا في المحوّلات غير المعايرة تباينياً | التوسيط المركزي (`All-but-the-Top`) أو استخدام نماذج تضمين مدرّبة تباينياً |
| **3. إخفاق `TF-IDF` بالكلمات فقط على العربية** | دقة تدريب عالية مع هبوط حاد في اختبار الجمل المصرفة أو اللهجية | اختلاف السوابق واللواحق (`التحويلات`/`حولت`/`محفظتي`) يكسر المطابقة التامة | دمج `char_wb (3–5)` مع `word (1–2)` داخل `FeatureUnion` |
| **4. إهمال المعايرة الاحتمالية للمصنّف الخطي** | درجات ثقة مفرطة أو غير قابلة لاستخدامها كعتبات توجيه (`Thresholds`) | الاعتماد على هامش القرار الخام دون معايرة `Platt`/`Isotonic` | تغليف `LogisticRegression` عبر `CalibratedClassifierCV` والتحقق على بيانات معايرة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: تفوق `Char(3-5)+Word TF-IDF` على `Word-Only` في اللهجات العربية، وأبرز سمات `Monroe Log-Odds`، وفصل المشترك اللفظي (`عين` و`ذهب`) وثبات التجميع المقنّع أمام `<PAD>`، وتوزيع عدم التناحي قبل التوسيط المركزي وبعده مع معاينة `Matryoshka` (`48 -> 24 -> 12`)، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/tfidf_and_embeddings_search.py --out /tmp/sdc_t04_s02.png
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_text_representations_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Jurafsky & Martin — Speech and Language Processing (SLP3): Vector Semantics & Embeddings](https://web.stanford.edu/~jurafsky/slp3/) — الفصل القياسي حول الدلالة المتجهية و`TF-IDF` و`Word2Vec` والتمثيلات السياقية.
- [scikit-learn — TfidfVectorizer API Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) — التوثيق الرسمي لخيارات `analyzer="char_wb"` و`sublinear_tf` و`ngram_range`.
- [Hugging Face Transformers — BERT Model Documentation](https://huggingface.co/docs/transformers/model_doc/bert) — مرجع إعداد `BertConfig` و`BertModel` واستخدام `attention_mask` و`last_hidden_state`.
- [Ethayarajh — How Contextual are Contextualized Word Representations? (EMNLP 2019)](https://arxiv.org/abs/1909.00512) — التحليل الهندسي لعدم التناحي (`Anisotropy`) وتفريق المعاني السياقية عبر طبقات `BERT`.
- [Mu & Viswanath — All-but-the-Top: Simple and Effective Postprocessing for Word Representations](https://arxiv.org/abs/1702.01417) — معالجة عدم التناحي عبر طرح المتوسط والاتجاهات المهيمنة.
- [Kusupati et al. — Matryoshka Representation Learning (NeurIPS 2022)](https://arxiv.org/abs/2205.13147) — تعلّم تضمينات متداخلة قابلة للتقليص السلس حسب ميزانية التخزين والاسترجاع.

### شروحات فيديو مختارة (YouTube)
- [StatQuest with Josh Starmer — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN — الحدس الهندسي لتشابه جيب التمام ومقارنة المتجهات النصية)*.
- [StatQuest with Josh Starmer — Word Embedding and Word2Vec, Clearly Explained](https://www.youtube.com/watch?v=viZrOnJclY0) *(EN — كيف تحوّل التضمينات الكلمات إلى تمثيلات كثيفة متقاربة دلالياً)*.
- [DataMListic — Term Frequency Inverse Document Frequency (TF-IDF) Explained](https://www.youtube.com/watch?v=zLMEnNbdh4Q) *(EN — شرح عملي لحساب أوزان `TF-IDF` وتفسيرها في الاسترجاع والتصنيف)*.
- [CodeEmporium — BERT Neural Network Explained](https://www.youtube.com/watch?v=xI0HHN5XKDo) *(EN — كيف يولّد `BERT` تمثيلات سياقية تفرّق معاني الكلمة الواحدة حسب الجملة)*.

---

[المحطة السابقة: معالجة العربية وتقطيع اللهجات والمقاييس](../01b-arabic-nlp-tokenization-and-benchmarks/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md)
