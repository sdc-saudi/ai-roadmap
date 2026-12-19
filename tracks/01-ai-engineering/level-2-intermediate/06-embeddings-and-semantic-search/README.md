[المحطة السابقة: بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات](../05b-provider-gateways-prompt-caching-and-tool-calling/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مخازن المتجهات والفهرسة](../07-vector-stores-and-indexing/README.md)

# التمثيلات الدلالية والبحث الدلالي (`Embeddings`، و`Arabic-BM25`، و`Matryoshka MRL`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/06-embeddings-and-semantic-search/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` مفاهيم الفضاء الدلالي ومفاضلات 2026 + `45 د` مقارنة التضمين الكثيف ضد BM25 العربي في Colab + `35 د` منحنى تقليص أبعاد Matryoshka وحجم الذاكرة + `30 د` بوابة `pytest`) |
| **المتطلبات السابقة** | الجبر الخطي للذكاء الاصطناعي ([`00-station-zero/11`](../../../../00-station-zero/11-linear-algebra-for-ai/README.md))، وبوابات المزودين ([`05b`](../05b-provider-gateways-prompt-caching-and-tool-calling/README.md)) |
| **الحزم الفعلية** | `numpy>=1.26`، `rank-bm25>=0.2.2`، `httpx>=0.27`، `pydantic>=2.9`، `sentence-transformers` (اختياري في الوضع الحي على Colab)، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/semantic_search_engine.py`](examples/semantic_search_engine.py) · [`examples/fixtures/multilingual_embeddings_fixture.json`](examples/fixtures/multilingual_embeddings_fixture.json) · [`assignment.md`](assignment.md) · [`tests/test_embeddings_checkpoint.py`](tests/test_embeddings_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في قواعد المعرفة المؤسسية ثنائية اللغة (عربي وإنجليزي)، يفشل الاعتماد على تقنية بحث واحدة مهما بلغت جودتها:

1. **فشل البحث اللفظي (`BM25` و`char n-grams`) أمام المرادفات العربية والبحث عبر اللغات:** عندما يبحث العميل عن «*كيف أجمد حسابي وأوقف سحب الرسوم الشهرية؟*» بينما تنص الوثيقة الرسمية على «*إيقاف الاشتراك مؤقتاً وتعليق الفوترة الدورية*»، لا يوجد تطابق حرفي واحد فتعود درجة `BM25` بقيمة **`0.0`**. ويتكرر العجز نفسه عندما يكتب الموظف سؤالاً بالعربية حول «*مدة تدوير مفاتيح الواجهة البرمجية*» بينما السياسة مكتوبة بالإنجليزية (`API Key Rotation Policy`).
2. **فشل التضمين الكثيف (`Dense Embeddings`) وحده أمام الأكواد والرموز الدقيقة:** الرموز الداخلية مثل `POL-409` و`ERR-503` و`POL-704` لا تحمل معنى لغوياً عاماً في الفضاء الدلالي للنموذج، فيتشتت الترتيب الدلالي بين سياسات متشابهة، بينما يلتقطها `BM25` فوراً في المرتبة `#1`.
3. **تضخّم كلفة الذاكرة عند ملايين المتجهات:** تخزين مليون متجه بأبعاد `1536` بدقة `float32` يستهلك أكثر من `6.14 GB` من الذاكرة العشوائية قبل بناء فهرس `HNSW` نفسه. هنا تأتي **نماذج ماتريوشكا (`Matryoshka Representation Learning — MRL`)** التي ترتّب التباين الدلالي في الأبعاد الأولى، فتتيح تقليص الأبعاد (`256 -> 128 -> 64`) مع إعادة التطبيع (`L2 Re-Normalization`) لتوفير `50%` إلى `75%` من الذاكرة بأقل أثر على الدقة.

### التوصية الإنتاجية الافتراضية (أواخر 2026) لنماذج التضمين متعددة اللغات

| فئة النموذج | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مفتوح المصدر (ذاتي الاستضافة / PDPL)** | **`BAAI/bge-m3`** (`1024d`، يدعم العربية والإنجليزية والتضمين الكثيف والمتفرق معاً) | **`intfloat/multilingual-e5-small`** (`384d`) أو **`multilingual-e5-large`** عند محدودية الذاكرة أو الحاجة لكمون أقل على `CPU` (تذكّر بادئة `query: ` و`passage: `) | استخدام نموذج إنجليزي فقط (مثل `all-MiniLM-L6-v2`) على مستندات عربية؛ تنهار جودة العربية بصمت |
| **عبر واجهة برمجية مُدارة (`API`)** | **`text-embedding-3-small`** مع تمرير `dimensions=256` أو `512` (دعم أصلي لتقليص MRL) | **`text-embedding-3-large`** (`dimensions=1024`) أو **`Cohere embed-v4`** عند الحاجة لأعلى دقة عربية عبر المجالات القانونية والمالية | تخزين `3072` بُعداً `float32` افتراضياً دون قياس منحنى `Recall@K` مقابل حجم الذاكرة |
| **استراتيجية الاسترجاع** | **بحث هجين (`Hybrid RRF`)** يجمع `Dense Cosine` + `BM25` مع تطبيع عربي (`أ/إ/آ ← ا`، حذف التشكيل، `ة ← ه`) | بحث كثيف فقط إذا خلت استعلاماتك تماماً من الأكواد وأسماء المنتجات والأرقام المرجعية | بدائل المقاطع الحرفية (`char 3-grams`) والتظاهر بأنها بحث دلالي عصبي |
| **حوكمة الفهرس (`Versioning`)** | حفظ `(model_id, dim, normalized=True)` في البيانات الوصفية للفهرس | فهرسة مزدوجة مؤقتة (`Blue/Green Re-index`) عند الترقية إلى نموذج تضمين جديد | خلط متجهات صادرة من نموذجين مختلفين أو بعدين مختلفين داخل الفهرس نفسه |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم التمثيلات الدلالية الكثيفة (`Dense Embeddings`) إذا كان نظامك يبحث حصراً بمعرّفات مهيكلة أو فواتير أو رموز أخطاء دقيقة (`SELECT ... WHERE invoice_id = ?`) أو قواعد بحث نصي دقيق (`PostgreSQL FTS` أو `BM25`) على مفردات تقنية مغلقة لا مرادفات فيها؛ كما لا تضف بنية تضمين إذا كان مجموع المستندات صغيراً وثابتاً (`< 100K` رمز) ويمكن تمريره مباشرة في سياق النموذج مع `Prompt Caching`.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    Q["User Query (AR / EN / Code)"] --> NORM["Arabic Orthographic Normalizer"]
    NORM --> BM25["BM25Okapi Lexical Index"]
    Q --> ENC["Dual-Mode Dense Encoder (MRL 256d)"]
    ENC --> TRUNC["MRL Prefix Truncate + L2 Re-Norm"]
    TRUNC --> COS["NumPy Matrix Dot Product"]
    BM25 --> RRF["Hybrid Reciprocal Rank Fusion (k=60)"]
    COS --> RRF
    RRF --> OUT["Ranked Top-K Documents"]
```

### 1. تشابه جيب التمام وتكافؤه مع الضرب النقطي للمتجهات المطبّعة (`Unit Norm`)

لأي متجه استعلام $\mathbf{q} \in \mathbb{R}^d$ ومتجه مستند $\mathbf{d} \in \mathbb{R}^d$:

$$\text{CosineSimilarity}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \, \|\mathbf{d}\|_2}$$

عندما نطبّع كل متجه مسبقاً بحيث يصبح طوله الإقليدي مساوياً للواحد ($\hat{\mathbf{q}} = \mathbf{q}/\|\mathbf{q}\|_2$ و$\hat{\mathbf{d}} = \mathbf{d}/\|\mathbf{d}\|_2$)، يختزل الحساب إلى عملية ضرب مصفوفي واحدة سريعة في `NumPy`:

$$\mathbf{s} = \hat{\mathbf{D}} \, \hat{\mathbf{q}} \in [-1, 1]^N$$

### 2. تقليص أبعاد ماتريوشكا (`Matryoshka Representation Learning — MRL`) وحساب الذاكرة

لأي بُعد مختار $m \le d$، نقتطع أول $m$ إحداثياً ثم **نعيد التطبيع الإقليدي إلزامياً** قبل حساب التشابه:

$$\hat{\mathbf{v}}_{1:m} = \frac{\mathbf{v}_{1:m}}{\|\mathbf{v}_{1:m}\|_2}, \qquad \text{RAM}_{\text{float32}}(N, m) = 4 \cdot m \cdot N \text{ bytes}$$

وبذلك تبلغ نسبة التوفير المباشر في ذاكرة المتجهات الخام:

$$\text{RAM Savings\%} = \left(1 - \frac{m}{d}\right) \times 100$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. خلط فضاءات متجهية غير متوافقة** | هبوط مفاجئ في `Recall@5` بعد تحديث نموذج التضمين دون إعادة بناء الفهرس | مقارنة متجهات `bge-m3` مع متجهات `text-embedding-3` في الفهرس نفسه | ربط كل فهرس ببصمة `(model_id, dim)` وإعادة الفهرسة بالكامل عند أي تغيير |
| **2. نسيان إعادة التطبيع بعد تقليص MRL** | تباين غير متوقع في درجات `Dot Product` بعد قص المتجه من `256` إلى `64` | الاقتطاع يُنقص معيار المتجه ليصبح $\|\mathbf{v}_{1:m}\|_2 < 1$ فيتحيز الترتيب لطول المتجه | تشغيل `truncate_and_renormalize()` بعد كل اقتطاع وقبل الحفظ أو البحث |
| **3. تطبيع عربي ناقص في BM25** | فشل استرجاع `"إيقاف"` عند كتابة `"ايقاف"` أو فشل `"سياسة"` مقابل `"سياسه"` | تباين الهمزات (`أ/إ/آ`) والتاء المربوطة (`ة/ه`) والتشكيل والأرقام الهندية (`٦٠`) | تطبيق `normalize_arabic_text()` بشكل متماثل على المستندات والاستعلامات |
| **4. تجاهل الأكواد الدقيقة في البحث الكثيف** | استعلام `"POL-409"` يعيد سياسات عامة في المرتبة `#1` ويدفع الوثيقة المطلوبة للأسفل | التضمين الكثيف يضعف في الرموز العشوائية غير الدلالية | دمج `Dense` مع `BM25` عبر `HybridRRFSearchEngine` |
| **5. غياب بادئة `query:` / `passage:` في عائلة `E5`** | انخفاض `MRR` بنحو `10%–18%` مقارنة بلوحة MTEB | نماذج `multilingual-e5` درّبت ببادئات غير متماثلة بين الاستعلام والمقطع | الالتزام بتوثيق كل نموذج (`query: ` للاستعلام و`passage: ` للوثيقة في `E5`) |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/semantic_search_engine.py`](examples/semantic_search_engine.py) بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API` / `SentenceTransformerLiveEmbedder`):** يدعم استدعاء OpenAI `/v1/embeddings` عبر `httpx` مع معامل `dimensions` (يقرأ `OPENAI_API_KEY` من `google.colab.userdata` في Colab ثم متغيرات البيئة)، أو تشغيل نماذج `sentence-transformers` متعددة اللغات (`BAAI/bge-m3` أو `intfloat/multilingual-e5-small`) محلياً وفي Colab.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VERIFIED_EMBEDDING_FIXTURE`):** يستخدم ملف التجهيز الموثق [`examples/fixtures/multilingual_embeddings_fixture.json`](examples/fixtures/multilingual_embeddings_fixture.json) بمتجهات `256` بُعداً مطبّعة على وحدة الطول ومرتّبة بأسلوب ماتريوشكا لإجراء المقارنة الكاملة (`Dense` ضد `BM25` ضد `Hybrid RRF` ومنحنى `256 -> 128 -> 64 -> 32 -> 16`) في ثوانٍ داخل `CI` دون تنزيل أوزان بمئات الميغابايت.

```bash
# تشغيل مقارنة Dense ضد Arabic-BM25 ضد Hybrid RRF ومنحنى تقليص Matryoshka
PYTHONDONTWRITEBYTECODE=1 python3 examples/semantic_search_engine.py

# تشغيل بوابة اختبارات إثبات البناء (8 اختبارات شاملة)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_embeddings_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **المفاهيم ومفاضلات 2026 (25 دقيقة):** فهم تكافؤ الضرب النقطي مع جيب التمام، واختيار النموذج متعدد اللغات المناسب، وحدود التضمين الكثيف وحده.
2. **المقارنة العملية في Colab (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لمقارنة `BM25` العربي ضد `Dense Cosine` ضد `Hybrid RRF` على المرادفات العربية والاستعلامات العابرة للغات والأكواد الدقيقة (`POL-409` و`ERR-503`).
3. **تجربة ماتريوشكا MRL (35 دقيقة):** تحليل منحنى `Recall@1` و`MRR` وحجم الذاكرة عند `256 -> 128 -> 64 -> 32 -> 16` وإكمال تحدي `# TODO` داخل الدفتر.
4. **بوابة إثبات البناء (30 دقيقة):** تنفيذ خطوات [`assignment.md`](assignment.md) واجتياز `pytest -v tests/test_embeddings_checkpoint.py` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI API — Vector Embeddings Guide](https://developers.openai.com/api/docs/guides/embeddings) — المرجع الرسمي لاختيار نماذج التضمين وتمرير معامل `dimensions` لتقليص الأبعاد.
- [Hugging Face — Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka) — شرح تطبيقي لآلية تدريب وتقليص أبعاد ماتريوشكا (`MRL`) وأثرها على التخزين والسرعة.
- [Sentence Transformers — Semantic Textual Similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html) — التوثيق الرسمي لحساب التشابه الجيبي واستخدام النماذج متعددة اللغات.
- [BAAI/bge-m3 — Multilingual & Multi-Granularity Embeddings](https://huggingface.co/BAAI/bge-m3) — بطاقة النموذج المرجعي مفتوح المصدر الداعم للعربية والبحث الكثيف والمتفرق معاً.
- [MTEB Leaderboard (Hugging Face)](https://huggingface.co/spaces/mteb/leaderboard) — لوحة المقارنة المعيارية لنماذج التضمين بما فيها مهام اللغة العربية.
- [NumPy Linear Algebra Reference (`numpy.linalg`)](https://numpy.org/doc/stable/reference/routines.linalg.html) — مرجع عمليات التطبيع الإقليدي وحاصل الضرب المصفوفي السريع.

### شروحات فيديو اختيارية (YouTube — تعمق إضافي)
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN — الحدس الهندسي والرياضي لمقياس التشابه الجيبي)*.
- [freeCodeCamp.org — Vector Search RAG Tutorial](https://www.youtube.com/watch?v=JEBDfGqrAUA) *(EN — تحويل النصوص إلى متجهات والبحث الدلالي عملياً)*.

[المحطة السابقة: بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات](../05b-provider-gateways-prompt-caching-and-tool-calling/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مخازن المتجهات والفهرسة](../07-vector-stores-and-indexing/README.md)
