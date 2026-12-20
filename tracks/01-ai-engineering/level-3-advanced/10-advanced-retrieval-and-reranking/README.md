[مشروع المستوى المتوسط: نظام سؤال وجواب RAG](../../level-2-intermediate/project-document-qa-rag-citations/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل متعدد الوسائط](../11-multimodal-integrations/README.md)

# الاسترجاع المتقدم وإعادة الترتيب ثنائية المراحل (`Hybrid Retrieval & Cross-Encoder Reranking`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` قراءة وقرارات معمارية + `50 د` بناء وتجربة Colab + `30 د` تحليل `NDCG@K` و`MRR` وميزانية الكمون + `30 د` بوابة اختبارات `pytest`) |
| **المتطلب السابق** | [مشروع المستوى المتوسط: نظام سؤال وجواب RAG (`project-document-qa-rag-citations`)](../../level-2-intermediate/project-document-qa-rag-citations/README.md) |
| **الحزم الفعلية** | `rank-bm25`، `qdrant-client`، `numpy`، `pydantic>=2.9`، `httpx`، `respx`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) · [`assignment.md`](assignment.md) · [`tests/test_retrieval_checkpoint.py`](tests/test_retrieval_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الاسترجاع الإنتاجية ثنائية اللغة (عربي/إنجليزي)، يفشل الاسترجاع أحادي المرحلة مهما تحسّن نموذج التضمين (`Bi-Encoder`) لسببين بنيويين:

1. **التنافر بين التطابق الحرفي والمعنى الدلالي:** البحث الكثيف (`Dense Vector Search`) يضغط الاستعلام في متجه واحد والوثيقة في متجه منفصل دون تفاعل متبادل بين رموزهما، فيضيع أمام الرموز الاصطلاحية الدقيقة مثل `ERR_409` و`GH-300` و`HTTP 429`. في المقابل، ينهار `BM25` أمام المرادفات العربية (`أجمد حسابي` مقابل `تعليق الباقة`) والاستعلامات العابرة للغات (`Arabic tokens` مقابل `كلفة الترميز العربي`).
2. **اختطاف المرتبة الأولى عبر المشتتات اللفظية (`Lexical Distractors`):** حتى بعد دمج `BM25` و`Qdrant` عبر `RRF`، قد تتقدم وثيقة عن `"تدوير مفاتيح API كل 30 يوماً"` على وثيقة `"تجديد شهادات TLS-1.3 قبل 30 يوماً"` لأن الاثنتين تشتركان في `"مفاتيح"` و`"تُلغى"` و`"30 يوماً"`. وحده **مُعيد الترتيب التفاعلي (`Cross-Encoder Reranker`)** الذي يقرأ الزوج `(Query, Document)` معاً داخل طبقات الانتباه الذاتي (`Full Cross-Attention`) يميز الإجابة الحقيقية ويرفعها إلى القمة ضمن ميزانية كمون صارمة.

بنهاية هذه المحطة ستبني وتقيس خط استرجاع ثنائي المراحل يقوم بما يلي:
- **المرحلة الأولى (`Stage 1 — Candidate Generation`):** محرك `BM25Okapi` فعلي مع تطبيع عربي (`أ/إ/آ ← ا`، حذف التشكيل والتطويل، `ة ← ه`، تحويل الأرقام الهندية إلى ASCII) + بحث كثيف فعلي داخل `QdrantClient(":memory:")` بمتجهات `numpy` مُطبَّعة المعيار (`L2-normalized`) مع عزل صلاحيات صارم (`tenant_acl`) + دمج الرتب التبادلي (`RRF, k=60`).
- **المرحلة الثانية (`Stage 2 — Cross-Encoder Reranking`):** استدعاء عقد `Cohere Rerank v2` (`POST https://api.cohere.com/v2/rerank`) عبر `httpx` في الوضع الحي (أو `BAAI/bge-reranker-v2-m3` محلياً في Colab) مع شريط `respx` مسجل حتمي لاختبارات `CI`، محكوم بسقف `candidate_pool_size` لحماية `p95 Latency SLA`.
- **تقييم كمي حاسم (`BenchmarkReport`):** إثبات بالأرقام تحسن `NDCG@5` و`MRR` مقارنة بكل من `BM25` و`Dense` و`Stage-1 RRF` مع تتبع تكلفة الكمون المضافة (`+ms`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة النظام | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **الاسترجاع اللفظي (`Stage 1a`)** | `BM25` مع تطبيع عربي (توحيد الهمزات، حذف التشكيل، الأرقام الهندية، الحفاظ على الأكواد) | `SPLADE` أو `BM25` المدمج داخل `Qdrant Sparse Vectors` عند التوسع لملايين الوثائق | التقطيع الحرفي الخام (`split()`) الذي يفشل عند وجود تشكيل أو همزة مختلفة |
| **الاسترجاع الكثيف (`Stage 1b`)** | `Qdrant` مع تضمين متعدد اللغات (`BAAI/bge-m3` أو `text-embedding-3-small`) بمسافة `Cosine` | `pgvector` داخل `PostgreSQL` إذا كانت استعلاماتك تتطلب ربطاً معاملاتياً (`JOIN` + `ACID`) | استخدام `char n-grams` أو متجهات تجزئة عشوائية بدلاً من تضمين دلالي حقيقي |
| **دمج القوائم (`Fusion`)** | **دمج الرتب التبادلي (`RRF, k=60`)** بدون الحاجة لمعايرة درجات المسافة غير المتجانسة | الدمج الخطي الموزون (`Convex Combination`) فقط بعد معايرة توزيعات الدرجات على مجموعة تحقق ثابتة | جمع درجة `BM25` الخام غير المحدودة مع تشابه `Cosine` مباشرة |
| **إعادة الترتيب (`Stage 2`)** | **`Cohere Rerank 3.5` (`/v2/rerank`)** سحابياً أو **`BAAI/bge-reranker-v2-m3`** للاستضافة السيادية (`PDPL`) على أفضل `15–25` مرشحاً | تجاوز المرحلة الثانية على الاستعلامات البسيطة ذات الثقة العالية لحفظ الكمون | تمرير `100+` وثيقة إلى `Cross-Encoder` أو بناء مُعيد ترتيب لفظي بسيط (`bigram overlap`) |
| **ضبط ميزانية الكمون** | تحديد `candidate_pool_size <= 25` ومراقبة `p95` مع قطع تلقائي (`Timeout Fallback`) إلى `Stage-1 RRF` | تخزين مؤقت لنتائج الاستعلامات المتكررة (`Semantic / Exact Cache`) قبل `Stage 2` | إطلاق `Reranker` دون سقف حجم للمرشحين أو دون مهلة زمنية (`timeout`) |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تضف طبقة `Cross-Encoder Reranking` ولا حتى بحثاً هجيناً متعدد المراحل في الحالات التالية:
> 1. **قاعدة معرفة صغيرة ومستقرة (`< 100K tokens`):** إذا كان المحتوى يتسع داخل نافذة سياق النموذج مع `Prompt Caching`، فإرسال الوثائق كاملة يلغي أخطاء الاسترجاع والتقطيع بالكامل ويكون أبسط وأرخص.
> 2. **ميزانية كمون فائقة الصرامة (`p95 < 50ms`):** تضيف طبقة `Cross-Encoder` الشبكية أو على `CPU` عادةً ما بين `60ms` و`180ms`؛ إذا كان تطبيقك محرك إكمال تلقائي فوري (`Autocomplete`)، فاكتفِ بالمرحلة الأولى (`BM25` + `HNSW`).
> 3. **استعلامات مهيكَلة حتمية (`Exact SQL / Key-Value Lookup`):** البحث برقم فاتورة أو معرف عميل داخل قاعدة بيانات علائقية يجب أن يُنفذ باستعلام فهرس مباشر لا بمحرك استرجاع احتمالي.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    Q["User Query (AR / EN)"] --> BM25["Stage 1a: BM25Okapi (Arabic Norm + ACL)"]
    Q --> QDR["Stage 1b: Qdrant Cosine Search (L2 Numpy + ACL)"]
    BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    QDR --> RRF
    RRF --> CAP["Candidate Pool Cap (top_n <= 25)"]
    CAP --> CE["Stage 2: Cross-Encoder (Cohere v2 / bge-reranker-v2-m3)"]
    CE --> TOPK["Top-K High-Precision Context + SLA Check"]
```

### 1. دمج الرتب التبادلي (`Reciprocal Rank Fusion — RRF`)

بما أن مقياس `BM25` غير محدود الأعلى بينما تشابه جيب التمام (`Cosine Similarity`) يقع في $[-1, 1]$، يدمج `RRF` القوائم عبر الرتبة فقط مع إمكانية الترجيح $w_r$:

$$\text{RRF}(d) = \sum_{r \in \{\text{BM25},\, \text{Dense}\}} \frac{w_r}{k + \text{rank}_r(d)}, \qquad k = 60$$

### 2. مقاييس جودة الترتيب المتدرج (`NDCG@K` و`MRR`)

بخلاف `Recall@K` الذي يكتفي بوجود الوثيقة ضمن أفضل $K$، يكافئ **`NDCG@K`** وضع الوثيقة الأعلى صلة (`grade = 3`) في المرتبة الأولى ويعاقب تأخيرها لوغاريتمياً:

$$\text{DCG@}K = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}$$

$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q^{*}}$$

حيث $\text{rank}_q^{*}$ هي رتبة أول وثيقة عالية الصلة ($\text{rel} \ge 2$) للاستعلام $q$.

### 3. معادلة ميزانية الكمون ثنائية المراحل (`Latency Budget`)

يرتبط زمن المرحلة الثانية خطياً بعدد المرشحين $N_{\text{pool}}$ الذين يمررون إلى `Cross-Encoder`:

$$T_{\text{total}}(N_{\text{pool}}) = T_{\text{stage1}} + T_{\text{overhead}} + N_{\text{pool}} \cdot t_{\text{doc}} \le T_{\text{SLA}}$$

لذلك فإن اختيار `candidate_pool_size` قرار هندسي مباشر يوازن بين احتمال دخول الإجابة الصحيحة (`Stage-1 Recall@N`) وبين عدم تجاوز سقف `p95 Latency`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. طغيان `BM25` عند جمع الدرجات الخام** | الاستعلامات بالمرادفات العربية تتراجع إلى ذيل القائمة رغم وجود تضمين دلالي جيد | جمع درجة `BM25` (`~12.0`) مباشرة مع درجة `Cosine` (`~0.80`) دون تطبيع | استخدام `RRF(k=60)` المبني على الرتبة بدلاً من الجمع المباشر للدرجات غير المتجانسة |
| **2. عمى التشكيل والهمزات والأرقام العربية** | فشل العثور على `"إيقاف"` عند البحث عن `"ايقاف"` أو `"٦٠"` عند البحث عن `"60"` | تمرير النص العربي الخام إلى `BM25Okapi` دون تطبيع صرفي | تطبيق `normalize_arabic()` (توحيد الهمزات، حذف التشكيل والتطويل، `ة ← ه`، تحويل الأرقام الهندية) على الفهرس والاستعلام معاً |
| **3. تضخم كمون `p95` وتجاوز `SLA`** | ارتفاع زمن الاستجابة من `110ms` إلى `850ms` بعد تفعيل `Reranker` | تمرير `100–200` مرشح إلى `Cross-Encoder` لكل استعلام | فرض سقف صارم لعدد المرشحين (`candidate_pool_size` بين `10` و`25`) مع قطع تلقائي (`Fallback`) إلى `Stage-1 RRF` عند المهلة |
| **4. اختطاف المرتبة الأولى عبر المشتتات اللفظية** | استعلام `"شهادات TLS كل 30 يوماً"` يعيد وثيقة `"مفاتيح API كل 30 يوماً"` في المرتبة `1` | تساوي التطابق السطحي في `Bi-Encoder` و`BM25` مع غياب فهم العلاقة بين الكلمات | تمرير أفضل المرشحين إلى `Cross-Encoder` (`Cohere Rerank v2` أو `bge-reranker-v2-m3`) الذي يفحص الزوج الكامل |
| **5. تسرب الصلاحيات بين المسار اللفظي والكثيف** | وثيقة مالية سرية (`tenant_acl="finance"`) تختفي من `Qdrant` لكنها تظهر من `BM25` | تطبيق ترشيح `Filter` داخل `Qdrant` فقط مع ترك فهرس `BM25` مشتركاً لجميع المستأجرين | عزل فهارس `BM25` حسب `tenant_acl` متزامناً مع `FieldCondition` داخل `Qdrant` قبل دمج `RRF` |
| **6. انحراف عتبة القبول بعد تبديل مُعيد الترتيب** | انخفاض مفاجئ في النتائج المقبولة بعد الانتقال من `bge-reranker` إلى `Cohere Rerank 3.5` | اختلاف معايرة احتمالات `relevance_score` بين نماذج `Cross-Encoder` المختلفة | إعادة معايرة عتبة الصلة على مجموعة تقييم ذهبية (`NDCG@5` و`MRR`) عند كل تغيير للنموذج |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) بنمطين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `COHERE_API_KEY` (من `google.colab.userdata` في Colab أولاً ثم `os.getenv`) ويرسل طلبات حقيقية عبر `httpx` إلى `POST https://api.cohere.com/v2/rerank` (مع توفر `LocalCrossEncoderReranker` لتشغيل `BAAI/bge-reranker-v2-m3` و`OpenAIEmbeddingsClient` للتضمين الحي).
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب موجه `respx.MockRouter` معزولاً يعيد تشغيل استجابات Cohere Rerank v2 المعايرة من [`examples/fixtures/cohere_rerank_cassette.json`](examples/fixtures/cohere_rerank_cassette.json) على مجموعة الاختبار ثنائية اللغة [`examples/fixtures/retrieval_benchmark.json`](examples/fixtures/retrieval_benchmark.json) دون أي كلفة مالية أو اعتماد شبكي.

```bash
# تشغيل مقارنة المراحل الأربع وقياس NDCG@5 وMRR والكمون
PYTHONDONTWRITEBYTECODE=1 python3 examples/hybrid_rrf_reranker.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً حتمياً دون اتصال)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_retrieval_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القراءة والقرارات المعمارية (25 دقيقة):** فهم حدود `Bi-Encoder` و`BM25`، ومعادلات `RRF` و`NDCG@K` و`MRR`، ومتى تتجنب إضافة `Reranker`.
2. **البناء والتشغيل في Colab (50 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لمقارنة `BM25` مقابل `Qdrant Dense` مقابل `Stage-1 RRF` على استعلامات عربية وإنجليزية وأكواد دقيقة.
3. **قياس الكسب وميزانية الكمون (30 دقيقة):** تشغيل `Stage-2 Cross-Encoder` وفحص جدول `BenchmarkReport` وتجربة أثر تغيير `candidate_pool_size` على `p95 Latency`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر و[`assignment.md`](assignment.md) واجتياز حزمة `pytest` كاملة بصفر أخطاء وتحذيرات.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Elasticsearch Reference — Reciprocal Rank Fusion (RRF)](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) — الصياغة القياسية لدمج الرتب التبادلي وضبط الثابت `k=60`.
- [Qdrant Documentation — Hybrid Queries](https://qdrant.tech/documentation/concepts/hybrid-queries/) — بناء الاستعلامات الهجينة والترشيح الصارم بالبيانات الوصفية داخل `Qdrant`.
- [Cohere Documentation — Rerank 2 Overview](https://docs.cohere.com/docs/rerank-2) — معمارية إعادة الترتيب متعددة اللغات وأثرها في رفع دقة `Top-K`.
- [Cohere API Reference — POST /v2/rerank](https://docs.cohere.com/v2/reference/rerank) — التوثيق الرسمي لعقد طلب واستجابة `Cohere Rerank v2`.
- [Sentence-Transformers — Cross-Encoder Usage](https://www.sbert.net/docs/cross_encoder/usage/usage.html) — تشغيل نماذج `Cross-Encoder` مفتوحة الأوزان محلياً.
- [Hugging Face — BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) — نموذج إعادة الترتيب متعدد اللغات المفتوح الموصى به للاستضافة السيادية.
- [Ragas — RAG Evaluation Documentation](https://docs.ragas.io/en/stable/) — قياس جودة الاسترجاع (`Context Precision` / `Context Recall`) ضمن خطوط التقييم.

### مراجع مرئية اختيارية (خارج وقت المحطة)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN — تعمق إضافي اختياري في فصول البحث الهجين وإعادة الترتيب)*.
- [freeCodeCamp.org — Vector Search RAG Tutorial](https://www.youtube.com/watch?v=JEBDfGqrAUA) *(EN — مراجعة تكميلية للبحث المتجهي والتمثيلات الدلالية)*.

[مشروع المستوى المتوسط: نظام سؤال وجواب RAG](../../level-2-intermediate/project-document-qa-rag-citations/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل متعدد الوسائط](../11-multimodal-integrations/README.md)
