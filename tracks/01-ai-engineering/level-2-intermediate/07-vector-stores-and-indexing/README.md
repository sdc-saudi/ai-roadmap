[المحطة السابقة: التمثيلات الدلالية والبحث الدلالي](../06-embeddings-and-semantic-search/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات](../08-rag-pipelines-and-citations/README.md)

# مخازن المتجهات والفهرسة (`Qdrant`، و`HNSW`، والتقطيع الواعي بالبنية، والترشيح المسبق)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/07-vector-stores-and-indexing/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` مفاضلة Qdrant مقابل pgvector وLanceDB + `45 د` التقطيع الواعي بالبنية عبر `tiktoken` وفهرسة `QdrantClient` في Colab + `35 د` إثبات تجويع التصفية اللاحقة ومعاملات `HNSW` + `30 د` بوابة `pytest`) |
| **المتطلبات السابقة** | التمثيلات الدلالية والبحث الدلالي ([`06-embeddings-and-semantic-search`](../06-embeddings-and-semantic-search/README.md)) |
| **الحزم الفعلية** | `qdrant-client>=1.12`، `tiktoken>=0.8`، `pydantic>=2.9`، `numpy>=1.26`، `httpx>=0.27`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vector_indexing_lab.py`](examples/vector_indexing_lab.py) · [`examples/fixtures/policy_documents.json`](examples/fixtures/policy_documents.json) · [`assignment.md`](assignment.md) · [`tests/test_vector_store_checkpoint.py`](tests/test_vector_store_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تخزين المتجهات في قاموس بايثون وملف JSON مسطّح ينهار فور الانتقال من تجربة تعليمية إلى بيئة إنتاج حقيقية لثلاثة أسباب بنيوية:

1. **التقطيع الأعمى يمزّق المعنى والرموز العربية:** تقطيع الوثيقة كل `N` حرفاً أو كلمة دون احترام عناوين `Markdown` والفقرات يفصل الشرط عن استثنائه ويكسر الروابط بين العنوان ومحتواه. التقطيع الإنتاجي يقسّم أولاً على حدود العناوين (`#` و`##` و`###`) والفقرات، ثم يفرض سقفاً حقيقياً للرموز عبر **`tiktoken` (`o200k_base`)** مع تداخل محسوب (`15%–20%`) ويحفظ `section_title` داخل البيانات الوصفية لكل مقطع.
2. **فخ التصفية اللاحقة (`Post-Filtering Starvation`) وتسرب المستأجرين (`Cross-Tenant Leakage`):** إذا طلبت من مخزن المتجهات أعلى `K=2` نتائج أولاً ثم صفّيت النتائج لاحقاً في بايثون حسب `tenant_id="tenant_beta"`، فقد يشغل `tenant_alpha` المقعدين الأولين وتعود لعميل `tenant_beta` **`0` نتائج** رغم وجود وثائق مطابقة لديه! الأسوأ من ذلك أن مجرد سحب مقاطع مستأجر آخر إلى طبقة التطبيق يفتح باب تسرب البيانات. الحل الوحيد المقبول إنتاجياً هو **الترشيح المسبق الصارم (`Strict Payload Pre-Filtering`)** داخل محرك المتجهات نفسه عبر `Filter(must=[MatchValue(...), Range(...)])`.
3. **مفاضلة الذاكرة والكمون والاسترجاع في `HNSW`:** البحث الدقيق (`Brute-Force Flat`) زمنه $O(N \cdot d)$ ويتباطأ بشدة بعد مئات الآلاف من المقاطع، بينما يوفر فهرس **`HNSW` (`Hierarchical Navigable Small World`)** زمن استعلام لوغاريتمي $O(\log N)$ تحكمه ثلاثة معاملات هندسية (`m` و`ef_construct` و`hnsw_ef`) وتقنية التكميم العددي (`int8 Scalar Quantization`).

### التوصية الإنتاجية الافتراضية (أواخر 2026): `Qdrant` مقابل `pgvector` مقابل `LanceDB`

| قاعدة المتجهات | التوصية الافتراضية (2026) | متى تختار هذا الخيار؟ | نقاط الضعف التي يجب الانتباه لها |
| :--- | :--- | :--- | :--- |
| **`Qdrant`** *(الافتراضي للبحث الهجين والأنظمة متعددة المستأجرين)* | **الخيار الأول لخدمات RAG المخصصة** (`HNSW` مدمج بالترشيح الصارم، بحث هجين كثيف+متفرق، تكميم `int8`/`binary`، ووضع `:memory:` / `path=` مطابق لعقد الخادم) | عند الحاجة لترشيح معقّد بالبيانات الوصفية (`tenant_id` + `Range`)، أو سرعة استرجاع عالية لملايين المتجهات، أو فصل قاعدة البحث عن قاعدة المعاملات | يتطلب إدارة خدمة منفصلة ومزامنة حذف/تحديث المستندات مع قاعدة البيانات الرئيسية |
| **`pgvector` (`PostgreSQL`)** | **الخيار الأول عندما تعيش بياناتك بالفعل في PostgreSQL** (`< 5M` متجه وتحتاج معاملات `ACID` وربط `JOIN` مباشر مع جداول الصلاحيات) | فرق صغيرة تريد تجنب إضافة بنية تحتية جديدة وتحتاج اتساقاً معاملاتياً فورياً بين جدول الوثائق وفهرس المتجهات (`hnsw` أو `pgvectorscale`) | يستهلك ذاكرة مشتركة مع استعلامات SQL التشغيلية، ويكون أبطأ في الترشيح الانتقائي الشديد دون فهارس جزئية مدروسة |
| **`LanceDB`** | **الخيار الأول للعمل المدمج بلا خادم (`Serverless / Local-First`)** فوق ملفات Apache Arrow/Lance على القرص أو `S3` | تطبيقات سطح المكتب، خطوط التحليل والتقييم، والأنظمة التي تفضّل تخزيناً رخيصاً على `S3` دون تشغيل خادم دائم | أقل ملاءمة لكتابة متزامنة عالية الكثافة من عشرات العُقد مقارنة بخادم `Qdrant` أو `PostgreSQL` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُنشئ عنقود مخزن متجهات مستقل ولا تُضبط فهرس `HNSW` إذا كان إجمالي مقاطعك أقل من `20,000` مقطع ثابت ويمكن فحصها بالضرب المصفوفي الدقيق في أقل من `3ms` (أو تمرير المعرفة مباشرة داخل نافذة السياق مع `Prompt Caching`)؛ ففي المجموعات الصغيرة جداً يضيف فهرس `HNSW` تعقيداً تشغيلياً وذاكرة روابط إضافية بلا مكسب ملموس في الكمون.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    DOC["Bilingual Markdown Policy"] --> CHK["Structure-Aware tiktoken Chunker<br/>(Headings + max_tokens + overlap)"]
    CHK --> DEL["1. Delete Stale Points by doc_id"]
    DEL --> VAL["2. Validate Pydantic v2 ChunkPayload"]
    VAL --> UPS["3. Upsert PointStruct into Qdrant HNSW"]
    Q["Query + tenant_id + doc_type + Date Range"] --> PRE["Qdrant Payload Pre-Filter<br/>(MatchValue + Range gte/lte)"]
    UPS --> PRE
    PRE --> HNSW["HNSW Graph Search (m, ef_construct, hnsw_ef)"]
    HNSW --> OUT["Tenant-Isolated Top-K Hits"]
```

### 1. معادلة استهلاك ذاكرة `HNSW` وأثر تكميم `int8`

لكل متجه من $N$ متجهات ببُعد $d$ وبعدد روابط $M$ في كل طبقة من الرسم البياني، يُقدّر حجم الذاكرة العشوائية (بالبايت) لتمثيل `float32` (`b = 4` بايت) مقارنةً بتكميم `int8` (`b = 1` بايت) مع عامل هامش هيكلي $\gamma \approx 1.25$:

$$\text{RAM}_{\text{HNSW}}(N, d, M, b) \approx N \cdot \Big(d \cdot b + 2 \cdot M \cdot 8\Big) \cdot \gamma$$

### 2. جدول المفاضلات الكمّية لمعاملات `HNSW` (لمليون متجه ببُعد `768`)

| ملف الإعداد | `m` | `ef_construct` | `hnsw_ef` | ذاكرة `FP32` (GB) | ذاكرة `INT8` (GB) | وفر `INT8` | `Recall@10` المتوقع | كمون `p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Memory-Lean Edge** | `8` | `64` | `32` | `3.73` | `1.04` | `72.0%` | `0.935` | `3.8 ms` |
| **2026 Production Default** | `16` | `128` | `64` | `3.87` | `1.19` | `69.2%` | `0.978` | `7.2 ms` |
| **High-Recall Compliance** | `32` | `256` | `128` | `4.17` | `1.49` | `64.3%` | `0.994` | `15.6 ms` |

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تجويع التصفية اللاحقة (`Post-Filter Starvation`)** | استعلام يعيد `0` نتائج لمستأجر معين رغم وجود مقاطع مفهرسة له | تنفيذ بحث `Top-K` بلا مرشح ثم تصفية النتائج في بايثون | تمرير `query_filter=Filter(must=[FieldCondition(...)])` مباشرة داخل `QdrantClient.query_points()` |
| **2. شبح المقاطع المتقادمة (`Stale Chunks`)** | عودة إجابتين متناقضتين (`90 يوماً` و`30 يوماً`) بعد تحديث السياسة | إضافة مقاطع النسخة الجديدة عبر `upsert` دون حذف مقاطع `doc_id` السابقة | تنفيذ `delete_document(doc_id)` عبر `FilterSelector` قبل إدراج المقاطع الجديدة |
| **3. انقطاع السياق على حدود التقطيع** | المقطع المسترجع يذكر الرقم دون العنوان أو الشرط المذكور قبل سطرين | تقطيع ثابت بلا تداخل وبلا حفظ `section_title` | استخدام `chunk_markdown_by_tokens()` بالتقسيم على العناوين وتداخل `15%–20%` عبر `tiktoken` |
| **4. استدعاء `Qdrant` المحلي دون فهم سلوكه** | توقّع قياس سرعة `HNSW` الحقيقية داخل `:memory:` | الوضع المحلي في `qdrant-client` ينفذ فحصاً دقيقاً (`Exact Scan`) مع التحقق من عقد `HnswConfigDiff` و`SearchParams` | استخدام `:memory:` / `path=` لاختبارات الصحة والترشيح في `CI`، وإجراء قياسات الكمون على حاوية خادم `Qdrant` الفعلية |
| **5. غياب فهارس حقول `Payload`** | تباطؤ استعلامات `Range(published_ts)` عند ملايين النقاط في الخادم | عدم إنشاء `Payload Index` على حقول `tenant_id` و`published_ts` في Qdrant | إنشاء فهارس `keyword` و`integer` على حقول الترشيح المتكررة عند تهيئة المجموعة |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/vector_indexing_lab.py`](examples/vector_indexing_lab.py) بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يتصل بخادم Qdrant بعيد (`QDRANT_URL` و`QDRANT_API_KEY`) عبر `google.colab.userdata` أو متغيرات البيئة مع التضمين الحي.
- **الوضع المحلي والحتمي (`MODE=OFFLINE_QDRANT_MEMORY`):** يشغّل عميل **`QdrantClient(":memory:")`** الحقيقي (أو التخزين الدائم على القرص عبر `QdrantClient(path=...)`) على ملف السياسات [`examples/fixtures/policy_documents.json`](examples/fixtures/policy_documents.json) لاختبار التقطيع عبر `tiktoken`، وعزل المستأجرين، ومرشح النطاق الزمني `Range`، وتنظيف المقاطع المتقادمة، وحفظ الفهرس على القرص بصفر مكالمات شبكية.

```bash
# تشغيل مختبر QdrantClient والتقطيع وإثبات تجويع التصفية اللاحقة وجدول HNSW
PYTHONDONTWRITEBYTECODE=1 python3 examples/vector_indexing_lab.py

# تشغيل بوابة اختبارات إثبات البناء (10 اختبارات شاملة)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_vector_store_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **مفاضلة قواعد المتجهات ومعاملات HNSW (25 دقيقة):** اختيار قاعدة المتجهات المناسبة (`Qdrant` مقابل `pgvector` مقابل `LanceDB`) وحساب ميزانية الذاكرة `FP32` ضد `INT8`.
2. **التقطيع الواعي بالبنية وفهرسة Qdrant في Colab (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لمقارنة تقطيع `tiktoken` عبر العناوين العربية والإنجليزية وفحص `HnswConfigDiff`.
3. **الترشيح المسبق وتجويع التصفية اللاحقة (35 دقيقة):** كسر البحث عبر التصفية اللاحقة لإثبات سقوط النتائج إلى `0` ثم التحقق من العزل الكامل عبر `Filter` و`Range` والتخزين المحلي على القرص.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر وخطوات [`assignment.md`](assignment.md) واجتياز `pytest -v tests/test_vector_store_checkpoint.py`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Qdrant Documentation — HNSW Indexing & Configuration](https://qdrant.tech/documentation/concepts/indexing/) — المرجع الرسمي لمعاملات `m` و`ef_construct` وفهرسة البيانات الوصفية.
- [Qdrant Documentation — Payload Filtering Concepts](https://qdrant.tech/documentation/concepts/filtering/) — شرح الترشيح المسبق المدمج مع الرسم البياني `HNSW` لمنع التجويع.
- [Qdrant Documentation — Collections & Vector Config](https://qdrant.tech/documentation/concepts/collections/) — إعداد المجموعات والمسافات والتكميم العددي.
- [Pinecone — Hierarchical Navigable Small Worlds (HNSW)](https://www.pinecone.io/learn/series/faiss/hnsw/) — شرح هندسي مصوّر لبنية الطبقات الهرمية في خوارزمية `HNSW`.
- [Pinecone — Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/) — مقارنة عملية لاستراتيجيات التقطيع وأثر التداخل وحجم المقطع.
- [pgvector — Open-Source Vector Similarity for PostgreSQL](https://github.com/pgvector/pgvector) — المرجع الرسمي لخيار `PostgreSQL` المعاملاتي.
- [LanceDB — Embedded Serverless Vector Database Docs](https://docs.lancedb.com/) — توثيق الخيار المدمج فوق صيغة `Lance` دون خادم.

### شروحات فيديو اختيارية (YouTube — تعمق إضافي)
- [Schovia — Vector Databases Explained Simply](https://www.youtube.com/watch?v=CmkNyA5lGTc) *(EN — كيف تعمل قواعد المتجهات وفهارس البحث التقريبي `ANN`)*.
- [freeCodeCamp.org — Production RAG with LangChain & Vector Databases](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN — مرجع عملي لمقارنة مخازن المتجهات وبناء الفهارس الإنتاجية)*.

[المحطة السابقة: التمثيلات الدلالية والبحث الدلالي](../06-embeddings-and-semantic-search/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات](../08-rag-pipelines-and-citations/README.md)
