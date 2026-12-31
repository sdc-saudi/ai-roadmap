[المحطة السابقة: خطوط معالجة اللغة بالمُشفّرات](../06-transformer-nlp-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md)

---

# المحطة 07 — `NER, Classification & Sequence Labeling` | استخراج الكيانات بمحاذاة `-100` و`Linear-Chain CRF` ومقياس `Strict Span F1`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/07-ner-classification-and-summarization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` متوافق مع `T4 GPU` و`CPU` حتمي بلا شبكة باستخدام `BertForTokenClassification` وطبقة `LinearChainCRF` في `PyTorch` ومقطّع `Rust WordPiece` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` محاذاة وسوم `BIO` على الرموز الفرعية `encoding.word_ids()` مع `ignore_index=-100` + `45 د` اشتقاق وتنفيذ `LinearChainCRF` الكامل في `PyTorch` عبر خوارزمية `Forward LogSumExp` و`Viterbi` وقيود انتقال `BIO` الصارمة + `35 د` إثبات فخ دقة الرموز `Token Accuracy > 80%` مقابل `Strict Entity Span F1 = 0.0` + `35 د` التدريب المشترك `BERT+CRF` والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 06 — خطوط معالجة اللغة بالمُشفّرات ثنائية الاتجاه](../06-transformer-nlp-pipelines/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ner_classify_summarize.py`](examples/ner_classify_summarize.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_ner_crf_checkpoint.py`](tests/test_ner_crf_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

استخراج الكيانات المسماة (`Named Entity Recognition — NER`) وتصنيف التسلسلات ليسا مطابقةً لقائمة كلمات ثابتة (`Gazetteer`) ولا فحصاً للأحرف الكبيرة (`isupper()`)، بل مسألة **وسم تسلسلات منظّمة (`Structured Sequence Labeling`)** تحكمها ثلاث ركائز هندسية أساسية تنهار الأنظمة الإنتاجية عند تجاهل أيٍّ منها:

1. **محاذاة وسوم `BIO` مع الرموز الفرعية (`Subword Alignment` عبر `ignore_index = -100`):** عندما يجزّئ مقطّع `WordPiece` جملة عربية مثل `"أطلقت أرامكو السعودية مشروعاً في الرياض ونيوم"`، تنقسم الكلمة الواحدة إلى عدة مقاطع فرعية (`##`). إسناد وسم الكيان لجميع المقاطع الفرعية يضاعف وزن الكلمات الطويلة ويشوّه حدود `B-` و`I-`؛ لذا نستخدم `encoding.word_ids()` لإسناد الوسم الذهبي إلى **أول مقطع فرعي فقط** من كل كلمة، وضبط جميع المقاطع التكميلية ورمزي `[CLS]` و`[SEP]` على القيمة **`-100`** المستثناة تلقائياً من دالة الخسارة.
2. **الحقل العشوائي الشرطي المتسلسل (`Linear-Chain CRF`) ضد الانتقالات المستحيلة:** يتخذ مصنّف `Softmax` المستقل قراراً منفصلاً لكل رمز، فينتج تسلسلات مكسورة نحوياً مثل `O -> I-ORG` أو `B-PER -> I-LOC` أو بدء الجملة بالوسم `I-ORG`. أمّا طبقة **`LinearChainCRF`** فوق انبعاثات `BertForTokenClassification` فتتعلم مصفوفة انتقالات $T \in \mathbb{R}^{K \times K}$ وتطبّق **قيود قواعد `BIO` الصارمة (`-1e4` للانتقالات غير القانونية)** مع **خوارزمية التقدم (`Forward Algorithm` عبر `LogSumExp`)** للتدريب و**فكّ فيتربي (`Viterbi Decoding`)** للاستدلال، فتمنع **`100%` من الانتقالات غير القانونية** برهاناً رياضياً وعملياً.
3. **فخ دقة الرموز (`Token Accuracy`) مقابل مقياس النطاق الصارم (`Strict Entity Span F1`):** لأن `75%–90%` من كلمات الوثائق الحقيقية تحمل الوسم `O`، يمكن لنموذج يقطع كل كيان مركّب في منتصفه (مثلاً استخراج `"أرامكو"` بدلاً من `"أرامكو السعودية"`) أن يحقّق **`Token Accuracy > 85%`** بينما درجته الحقيقية على مقياس **`seqeval Strict Entity Span F1`** تساوي **`0.0%`** تماماً!

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **استخراج كيانات عالية الحجم وبمخطط ثابت (`PER` و`ORG` و`LOC` و`IBAN`)** | **`ModernBERT` أو `AraBERT / CAMeLBERT` + `Linear-Chain CRF`** | استخدم `GLiNER` للكيانات الصفرية (`Zero-Shot`) عندما تتغير فئات الكيانات باستمرار بلا بيانات مصنّفة | بناء `NER` بقوائم كلمات يدوية (`Gazetteer`) أو استدعاء `LLM` ضخم لكل وثيقة بتكلفة مرتفعة |
| **تقييم نماذج `NER` قبل الإطلاق الإنتاجي** | **`Strict Entity-Level Span F1` (`seqeval`) لكل فئة + `Macro/Micro F1`** | أضف `Partial/Relaxed Span F1` كمؤشر تشخيصي ثانوي لفهم أخطاء الحدود فقط | الاعتماد على `Token Accuracy` في لوحات المتابعة أو قرارات الترقية الإنتاجية |
| **معالجة تجزئة الكلمات العربية والمركّبة في `Token Classification`** | **محاذاة `encoding.word_ids()` مع `-100` للمقاطع التكميلية والرموز الخاصة** | استخدم استراتيجية `B-` لأول مقطع و`I-` للمقاطع التالية فقط إذا طبّقت تجميعاً متسقاً عند الاستدلال | حساب خسارة `CrossEntropy` على كل المقاطع الفرعية دون استبعادها بالقيمة `-100` |
| **الكيانات المتداخلة (`Nested NER`) أو المخططات متعددة الحقول المعقّدة** | **مصنّف نطاقات (`Span Classifier`) أو `LLM` مع فكّ تشفير مقيّد (المحطة 08)** | استخدم `BIO + CRF` القياسي للكيانات المسطّحة غير المتداخلة (أسرع وأكثر استقراراً) | إجبار ترميز `BIO` المسطّح على تمثيل كيانين متداخلين فوق نفس الكلمة |

> **متى تستخدم `BERT+CRF` المخصص بدلاً من استخراج الكيانات عبر LLM؟**
> 1. **المعالجة الكثيفة وزمن الاستجابة الصارم:** معالجة ملايين السجلات الإخبارية أو المالية أو الحكومية تتطلب نموذجاً يعمل بزمن `< 10 ms` للوثيقة وبتكلفة شبه صفرية مقارنة بالنماذج التوليدية (`LLM`).
> 2. **الالتزام الحرفي بمواقع النص (`Exact Character Offsets`):** يُرجع `BERT+CRF` فهارس دقيقة غير قابلة للهلوسة ولا يُعيد صياغة الأسماء العربية أو يحذف أجزاء منها كما قد يفعل النموذج التوليدي.
> 3. **توفر بضع مئات من الجمل الموسومة بمجال العمل:** يكفي تدريب `AraBERT+CRF` على `500–2000` جملة مصنّفة ليتفوق في الدقة والاتساق والخصوصية المحلية على أوامر `Few-Shot` في نماذج لغوية عامة أكبر منه بمئات المرات.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    SENT["Arabic/EN Words + BIO Tags"] --> WP["Rust WordPiece<br/>(encoding.word_ids())"]
    WP --> ALIGN["Subword Alignment<br/>(First Piece = Label · Rest = -100)"]
    ALIGN --> BERT["BertForTokenClassification<br/>(Emissions E[t, k])"]
    BERT --> CRF["LinearChainCRF<br/>(Forward LogSumExp + BIO Mask + Viterbi)"]
    CRF --> EVAL["Strict Entity Span F1<br/>(type, start, end) vs Token Acc"]
```

### 1. درجة التسلسل في `Linear-Chain CRF` ودالة الخسارة السالبة للوغاريتم الاحتمال

$$s(x, y) = T_{\text{start}, y_1} + \sum_{t=1}^{T} E_{t, y_t} + \sum_{t=2}^{T} T_{y_{t-1}, y_t} + T_{y_T, \text{end}}$$

$$\mathcal{L}_{\text{CRF}}(x, y^*) = \log Z(x) - s(x, y^*) = \log\!\left(\sum_{y \in \mathcal{Y}^T} \exp\bigl(s(x, y)\bigr)\right) - s(x, y^*) \ge 0$$

### 2. تكرار خوارزمية التقدم (`Forward LogSumExp`) وفكّ فيتربي (`Viterbi DP`)

$$\alpha_t(k) = E_{t, k} + \operatorname{LogSumExp}_{j=1}^{K}\!\left(\alpha_{t-1}(j) + T_{j, k}\right), \qquad \log Z(x) = \operatorname{LogSumExp}_{k=1}^{K}\!\left(\alpha_T(k) + T_{k, \text{end}}\right)$$

$$\delta_t(k) = E_{t, k} + \max_{j \in \{1,\dots,K\}}\!\left(\delta_{t-1}(j) + T_{j, k}\right), \qquad \hat{y} = \arg\max_{y \in \mathcal{Y}^T} s(x, y)$$

حيث تُضبط جميع الانتقالات المخالفة لقواعد `BIO` (مثل `O -> I-ORG` و`B-PER -> I-LOC`) داخل $T$ على قيمة حاجبة (`-1e4`).

### 3. مقياس النطاق الكامل الصارم (`Strict Entity-Level Span F1`)

$$\text{Precision}_{\text{span}} = \frac{|\mathcal{G} \cap \mathcal{P}|}{|\mathcal{P}|}, \qquad \text{Recall}_{\text{span}} = \frac{|\mathcal{G} \cap \mathcal{P}|}{|\mathcal{G}|}, \qquad F_1^{\text{strict}} = \frac{2\,\text{Precision}_{\text{span}}\,\text{Recall}_{\text{span}}}{\text{Precision}_{\text{span}} + \text{Recall}_{\text{span}}}$$

حيث يمثّل كل عنصر في $\mathcal{G}$ و$\mathcal{P}$ ثلاثيةً صارمة `(entity_type, start_word, end_word)`.

---

## 3. أعطال استخراج الكيانات الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان `-100` للمقاطع الفرعية التكميلية** | انقسام الكيان الواحد إلى كيانين أو تراجع حاد في `Span F1` على الأسماء العربية | تكرار وسم `B-ORG` على كل مقطع `##` من نفس الكلمة | استخدام `encoding.word_ids()` ووسم أول مقطع فقط وإسناد `-100` للبقية |
| **2. استخدام `argmax` مستقل بلا طبقة `CRF`** | ظهور وسوم مستحيلة (`O -> I-LOC` أو `B-ORG -> I-PER`) تكسر محلل الكيانات | تجاهل الاعتمادية المتسلسلة بين الوسم $y_{t-1}$ والوسم $y_t$ | إضافة `LinearChainCRF` بقيود انتقال `BIO` صارمة وفكّ `Viterbi` |
| **3. قياس الأداء عبر `Token Accuracy` وحدها** | تقارير تظهر دقة `87%` بينما النظام يفشل في استخراج أي اسم منظمة مركّب كاملاً | هيمنة رموز `O` تبتلع أخطاء حدود الكيانات | اعتماد `seqeval` (`Strict Entity Span F1`) كبوابة قبول وحيدة |
| **4. فيضان عددي (`NaN`) عند حساب دالة التقسيم $Z(x)$** | انهيار التدريب إلى `NaN` بعد خطوات قليلة | حساب `exp(score)` مباشرةً بدلاً من المجال اللوغاريتمي | تنفيذ `Forward Algorithm` حصرياً عبر `torch.logsumexp` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: خريطة حرارة مصفوفة انتقالات `LinearChainCRF` المتعلّمة مع الانتقالات المحجوبة، وإثبات فخ `Token Accuracy > 85%` مقابل `Strict Span F1 = 0%`، ومنحنى هبوط خسارة `CRF NLL` وحجب `100%` من الانتقالات غير القانونية، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/ner_classify_summarize.py --out /tmp/sdc_t04_s07.png
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_ner_crf_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hugging Face LLM Course — Token Classification (NER)](https://huggingface.co/learn/llm-course/chapter7/2) — الدليل التطبيقي القياسي لمحاذاة الرموز الفرعية عبر `word_ids()` و`-100` في `NER`.
- [Hugging Face Transformers — Token Classification Guide](https://huggingface.co/docs/transformers/tasks/token_classification) — التوثيق الرسمي لتدريب وتقييم نماذج تصنيف الرموز.
- [Jurafsky & Martin — Speech and Language Processing (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — المرجع الأكاديمي الكامل لوسم التسلسلات و`BIO` و`CRF` وفكّ `Viterbi`.
- [seqeval — Python Framework for Sequence Labeling Evaluation (GitHub)](https://github.com/chakki-works/seqeval) — المكتبة المعيارية لحساب `Strict Entity-Level Span F1`.
- [Lample et al. (NAACL 2016) — Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) — الورقة التأسيسية لدمج الشبكات العصبية مع طبقة `Linear-Chain CRF`.
- [Huang et al. (2015) — Bidirectional LSTM-CRF Models for Sequence Tagging](https://arxiv.org/abs/1508.01991) — الورقة المرجعية لفعالية طبقة `CRF` في فرض قيود تسلسل الوسوم.

### شروحات فيديو مختارة (YouTube)
- [Hugging Face — Data Processing for Token Classification](https://www.youtube.com/watch?v=iY2AZYdZAr0) *(EN — شرح رسمي مباشر لكيفية محاذاة وسوم `BIO` على الرموز الفرعية باستخدام `-100`)*.
- [ritvikmath — Conditional Random Fields: Data Science Concepts](https://www.youtube.com/watch?v=rI3DQS0P2fk) *(EN — شرح واضح لحدس `Linear-Chain CRF` ومقارنته بنماذج ماركوف)*.
- [At A Glance! — Conditional Random Fields (CRF) in NLP](https://www.youtube.com/watch?v=SJ6XZfLH2c0) *(EN — تفصيل مصفوفة الانتقالات ودالة التقسيم وفكّ `Viterbi` في وسم التسلسلات)*.

---

[المحطة السابقة: خطوط معالجة اللغة بالمُشفّرات](../06-transformer-nlp-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md)
