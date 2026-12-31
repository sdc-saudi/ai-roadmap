[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: معالجة العربية وتقطيع اللهجات والمقاييس](../01b-arabic-nlp-tokenization-and-benchmarks/README.md)

---

# المحطة 01 — `Text Normalization and Tokenization` | تطبيع النصوص وتقطيعها (`Unicode` و`BPE` و`WordPiece` و`Unigram`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/01-text-normalization-and-tokenization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة ورسوم `PNG` تشخيصية مدمجة) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` تدقيق مخاطر `Unicode` وسياسات التطبيع العربية + `35 د` تدريب مقطّعات `tokenizers` بلغة `Rust` لخوارزميات `BPE` و`WordPiece` و`Unigram` + `25 د` مقارنة `o200k_base` وإتمام `# TODO` + `20 د` بوابة `pytest` والواجب) |
| **المتطلبات السابقة** | [`Python`](../../../../00-station-zero/02-python/README.md) · [`Linear Algebra`](../../../../00-station-zero/11-linear-algebra-for-ai/README.md) · [`Probability & Info Theory`](../../../../00-station-zero/13-probability-statistics-and-info-theory/README.md) · [المسار 03: التعلّم العميق](../../../03-deep-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/arabic_bpe_tokenizer.py`](examples/arabic_bpe_tokenizer.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_tokenization_checkpoint.py`](tests/test_tokenization_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تصل النصوص العربية والإنجليزية في بيئة الإنتاج محمّلة بتشوهات خفية لا يراها المستخدم بالعين المجردة: علامات اتجاه غير مرئية (`\u200B` و`\u200F` و`\u202A`)، وحرف التطويل (`\u0640`)، وتفاوت كتابة الهمزات (`أ` و`إ` و`آ` و`ا`)، وتباين الألف المقصورة والياء (`ى` و`ي`)، والتاء المربوطة والهاء (`ة` و`ه`)، والأرقام الشرقية (`٠–٩`)، إضافة إلى التشكيل الجزئي. أي خلل في مرحلة **التطبيع الواعي بالمهمة (`Task-Aware Normalization`)** أو في اختيار خوارزمية **التقطيع الفرعي (`Subword Tokenization`)** ينعكس مباشرة على جودة الاسترجاع، وسلامة استخراج الكيانات المسماة (`NER`)، وتكلفة التشغيل في النماذج اللغوية.

يبني هذا المختبر عملياً خطين متكاملين دون أي محاكاة شكلية:
- **تدقيق التطبيع الواعي بالمهمة ومخاطر `Unicode`:** تنفيذ ملفّين صريحين قابلين للتهيئة (`search_recall` مقابل `morphology_ner_preserving`) وإثبات كمي لرفع استدعاء البحث المزعج من `0%` إلى `100%` عند التطبيع الهجومي، مع إثبات مصاحب بأن التطبيع نفسه يُحدث تصادماً دلالياً كاملاً في الأزواج الصرفية الحساسة (`مَدْرَسَة` مقابل `مُدَرِّسَة`، و`كرة` مقابل `كره`، و`عَلِمَ` مقابل `عِلْم`، و`أَمِين` مقابل `آمِين`).
- **تدريب 3 مقطّعات حقيقية بمكتبة `tokenizers` المبنية بلغة `Rust` محلياً:** تدريب **`ByteLevel BPE`** و**`WordPiece`** و**`Unigram LM`** على مجموعة نصوص ثنائية اللغة (عربي وإنجليزي تقني وإخباري) ومقارنتها مع **`tiktoken` (`o200k_base`)** من حيث **معدّل تجزئة الرموز (`Token Fertility`)**، و**البايتات لكل رمز (`Bytes-per-Token`)**، و**نسبة التكافؤ (`Parity Ratio`)**، و**تفتت تراجع بايتات `UTF-8`**، و**سلامة الترميز وفك الترميز بلا فقد (`Lossless Round-Trip`)**.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **بناء محرك بحث معجمي (`BM25` / فهرسة مستندات عربية)** | **تطبيع `search_recall` موحّد وقت الفهرسة والاستعلام** (إزالة علامات الاتجاه والتطويل والتشكيل وتوحيد الألف والياء والأرقام) | عطّل طيّ التاء المربوطة `ة` إلى `ه` في القواميس القانونية والطبية حيث تفرق الحروف بين مصطلحين مختلفين | تطبيع المستندات دون تطبيع استعلامات المستخدم بالسياسة نفسها |
| **تدريب أو استدلال نماذج `NER` والتحليل الصرفي والتوليد الفصيح** | **تطبيع `morphology_ner_preserving` محافظ** (تنظيف `NFKC` وعلامات `Bidi`/`Zero-Width` والتطويل فقط مع إبقاء الهمزات والتاء المربوطة والتشكيل) | أضف إزالة التشكيل فقط إذا كانت بيانات التدريب غير مشكّلة أصلاً وتسبّب تشويشاً عشوائياً | تمرير نص التدريب التوليدي على تطبيع البحث الذي يحوّل `مدرسة` إلى `مدرسه` ويفسد الإملاء |
| **تدريب مقطّع فرعي حديث لنموذج لغوي متعدد اللغات** | **`ByteLevel BPE` (أو `Unigram LM` مع تراجع البايتات `byte_fallback`) بحجم قاموس `64k–200k`** | اختر **`WordPiece`** فقط عند التوافق مع نماذج عائلة `BERT` الكلاسيكية القائمة | التقطيع بالكلمات (`split()`) أو استخدام مقطّع بلا تراجع بايتات يولّد رموز `[UNK]` للغة العربية |

> **متى يدمر التطبيع النصي دقة النموذج؟**
> 1. **تصادم المعاني والكيانات المسماة (`NER & Homograph Collision`):** طيّ الهمزات وإزالة التشكيل وطيّ `ة` إلى `ه` يدمج أزواجاً مختلفة تماماً في المعنى والتصنيف النحوي مثل `مَدْرَسَة` (مؤسسة تعليمية) مع `مُدَرِّسَة` (معلمة)، و`كرة` مع `كره`، و`عَلِمَ` (فعل) مع `عِلْم` (اسم)، و`أَمِين` (اسم علم) مع `آمِين`.
> 2. **انزياح التوزيع بين التدريب والاستدلال (`Train-Serve Skew`):** إذا دُرّب نموذج لغوي على نصوص عربية طبيعية تحوي الهمزات والتاء المربوطة، ثم أُزيلت تلك الحروف عند الاستدلال، تتفتت الرموز إلى شظايا غير مألوفة وتهبط دقة الفهم والتوليد.
> 3. **تلف النصوص المولّدة (`Corrupted Generation`):** تدريب نموذج توليدي على نصوص مطيّة الهمزات والياءات يجعله يولّد لغة عربية مشوّهة إملائياً وغير صالحة للنشر الإنتاجي.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["Raw Bilingual Text<br/>(Arabic + English + Bidi/Tatweel)"] --> PROF{"Task Profile?"}
    PROF -- "Lexical Search" --> SR["search_recall<br/>(NFKC + Strip Marks + Fold Alef/Yeh/Teh)"]
    PROF -- "NER / Morphology / LLM" --> MN["morphology_ner_preserving<br/>(Clean Bidi/Tatweel + Keep Hamzas/Teh)"]
    SR --> TOK["Rust tokenizers + tiktoken<br/>(ByteLevel BPE / WordPiece / Unigram / o200k)"]
    MN --> TOK
    TOK --> MET["Audit Metrics<br/>(Fertility · Bytes/Token · Parity · 0 UNK)"]
```

### 1. معدّل تجزئة الرموز (`Token Fertility`) ونسبة الضغط (`Bytes-per-Token`)

يقيس **معدّل تجزئة الرموز** متوسط عدد الرموز الفرعية الناتجة عن كل كلمة في النص، بينما تقيس **كفاءة الضغط** عدد بايتات `UTF-8` التي يمثلها كل رمز (الحرف العربي يشغل بايتَين في `UTF-8` مقابل بايت واحد للحرف اللاتيني):

$$\text{Fertility} = \frac{N_{\text{tokens}}}{N_{\text{words}}}, \qquad \text{Bytes-per-Token} = \frac{N_{\text{UTF-8 bytes}}}{N_{\text{tokens}}}$$

### 2. نسبة التكافؤ عبر اللغات (`Cross-Lingual Parity Ratio`)

للمقارنة العادلة على جمل متوازية تحمل المعنى نفسه بالعربية والإنجليزية، نُعرّف نسبة التكافؤ:

$$\rho_{\text{AR/EN}} = \frac{T_{\text{AR}}}{T_{\text{EN}}}$$

كلما اقتربت $\rho_{\text{AR/EN}}$ من `1.0` كان المقطّع أكثر عدلاً وكفاءة للعربية، وكلما ارتفعت زادت تكلفة المعالجة وتقلصت نافذة السياق المتاحة.

### 3. دالة الإمكان اللوغاريتمي لنموذج `Unigram LM` عبر خوارزمية `EM`

على عكس `BPE` التصاعدي (الذي يبدأ بالحروف أو البايتات ويدمج الأزواج الأكثر تكراراً)، يبدأ **`Unigram LM`** بقاموس مرشّح كبير ثم يقلّمه تنازلياً عبر تعظيم دالة الإمكان اللوغاريتمي للبيانات (حيث $S(x_i)$ مجموعة التقطيعات الممكنة للتسلسل $x_i$):

$$\mathcal{L}(\theta) = \sum_{i=1}^{N} \log P(x_i) = \sum_{i=1}^{N} \log \sum_{z \in S(x_i)} \prod_{k=1}^{|z|} p(z_k)$$

---

## 3. أعطال التطبيع والتقطيع الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. علامات الاتجاه غير المرئية (`\u200B` و`\u200F`)** | تطابق حرفي فاشل رغم تطابق الكلمتين بصرياً على الشاشة | نسخ النصوص من ملفات `PDF` أو متصفحات يترك محارف تحكم غير مرئية | تنظيف نطاقات `Bidi` و`Zero-Width` دائماً حتى في الملف المحافظ `morphology_ner_preserving` |
| **2. تفتت الحرف العربي إلى بايتين مفردين (`UTF-8 Byte Fallback`)** | ارتفاع `Fertility` إلى `3.5–5.0` وهبوط `Bytes-per-Token` دون `2.0` | صغر تمثيل العربية في بيانات تدريب المقطّع فيتراجع لرموز البايت المفردة | فحص `utf8_byte_fallback_ratio` واستخدام مقطّع موسّع القاموس أو مخصص للعربية |
| **3. ظهور رموز `[UNK]` في `WordPiece`** | اختفاء أسماء الأعلام والأرقام والرموز الخاصة واستبدالها بالرمز `[UNK]` | افتقار `WordPiece` التقليدي إلى تراجع على مستوى البايتات | تفضيل `ByteLevel BPE` أو `Unigram` مع `byte_fallback` لضمان `0` رموز مجهولة |
| **4. تطبيق `search_recall` على مدخلات `NER`** | خلط الكيانات المتشابهة وتراجع `F1` على الأسماء والصفات المشتقة | طيّ الهمزات والتاء المربوطة وإزالة التشكيل يمحو الإشارات الصرفية | فصل ملف التطبيع بين البحث المعجمي (`search_recall`) والنماذج اللغوية (`morphology_ner_preserving`) |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مقارنة معدّل تجزئة الرموز وكفاءة الضغط (`Bytes/Token`) بين `Rust ByteLevel BPE` و`Rust WordPiece` و`Rust Unigram LM` و`tiktoken o200k_base` على النصوص العربية والإنجليزية مع مفاضلة الاستدعاء مقابل التصادم الصرفي، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/arabic_bpe_tokenizer.py --out /tmp/sdc_t04_s01.png
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_tokenization_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hugging Face LLM Course — Tokenizers Overview](https://huggingface.co/learn/llm-course/chapter2/4) — مدخل هندسي شامل لكيفية عمل المقطّعات الحديثة ومراحل ما قبل التقطيع وما بعده.
- [Hugging Face LLM Course — Byte-Pair Encoding (BPE) Tokenization](https://huggingface.co/learn/llm-course/chapter6/5) — شرح خطوة بخطوة لخوارزمية دمج أزواج البايتات وتدريبها.
- [Hugging Face Tokenizers Documentation (Rust Engine)](https://huggingface.co/docs/tokenizers/index) — التوثيق الرسمي لمكتبة `tokenizers` السريعة المكتوبة بلغة `Rust`.
- [Jurafsky & Martin — Speech and Language Processing (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — المرجع الأكاديمي القياسي في تطبيع النصوص وخوارزميات التقطيع الفرعي.
- [Sennrich et al. — Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) — الورقة التأسيسية لتطبيق `BPE` في معالجة اللغات الطبيعية.
- [Kudo — Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates (Unigram)](https://arxiv.org/abs/1804.10959) — الاشتقاق الأصلي لنموذج `Unigram LM` وخوارزمية `EM` للتقليم.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN — بناء مقطّع `ByteLevel BPE` من الصفر وتشخيص مشكلات اللغات غير اللاتينية والرموز الخاصة)*.
- [Hugging Face — Byte Pair Encoding Tokenization](https://www.youtube.com/watch?v=HEikzVL-lZU) *(EN — شرح بصري مركز لخطوات تدريب `BPE` ودمج الأزواج)*.
- [Hugging Face — WordPiece Tokenization](https://www.youtube.com/watch?v=qpv6ms_t_1A) *(EN — الفارق العملي والرياضي بين معيار الدمج في `WordPiece` و`BPE`)*.

---

[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: معالجة العربية وتقطيع اللهجات والمقاييس](../01b-arabic-nlp-tokenization-and-benchmarks/README.md)
