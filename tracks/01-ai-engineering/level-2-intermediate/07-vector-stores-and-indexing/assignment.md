# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مخازن المتجهات والفهرسة

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات بناء فهرس متجهات حقيقي باستخدام **`QdrantClient`** مع تقطيع واعٍ بعناوين `Markdown` وحدود `tiktoken` (`o200k_base`)، وضبط معاملات `HnswConfigDiff(m, ef_construct)` و`SearchParams(hnsw_ef)`، وفرض عزل المستأجرين والترشيح الزمني المسبق (`MatchValue` + `Range`)، وحذف المقاطع المتقادمة عند التحديث.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع الفحوص الآلية في [`tests/test_vector_store_checkpoint.py`](tests/test_vector_store_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التقطيع الواعي بالبنية (`tiktoken`)** | حفظ `section_title` + تداخل فعلي + `token_count <= max_tokens` | تقسيم النصوص العربية والإنجليزية على حدود العناوين والفقرات ثم نافذة الرموز |
| **إعداد فهرس `HNSW` في `Qdrant`** | `m == 24` و`ef_construct == 160` | تحقق إعداد `HnswConfigDiff` داخل `VectorParams` ورفض `ef_construct < m` |
| **عزل المستأجرين (`Tenant ACL`)** | `0` تسرب بين `tenant_alpha` و`tenant_beta` | فرض `MatchValue` على `tenant_id` داخل `QdrantClient.query_points()` |
| **الترشيح المركّب (`MatchValue` + `Range`)** | عزل سياسات `2026` عن سياسة `2024` الملغاة | تطبيق `Range(gte=..., lte=...)` على `published_ts` مع `doc_type` |
| **إثبات تجويع التصفية اللاحقة** | `post_filter_hits == 0` مقابل `pre_filter_hits == 2` | إثبات فشل التصفية اللاحقة في بايثون ونجاح الترشيح المسبق في Qdrant |
| **تنظيف المقاطع المتقادمة والتخزين الدائم** | اختفاء المقاطع القديمة + بقاء الفهرس بعد إعادة الفتح | حذف مقاطع `doc_id` قبل `upsert` وإثبات عمل `QdrantClient(path=...)` على القرص |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص التقطيع الواعي بالبنية وعقود `ChunkPayload` (10 دقائق)
افحص [`examples/vector_indexing_lab.py`](examples/vector_indexing_lab.py) و[`examples/fixtures/policy_documents.json`](examples/fixtures/policy_documents.json)، وتأكد من:
1. كيف يحافظ `chunk_markdown_by_tokens()` على `section_title` لكل مقطع ويلتزم بحدود `tiktoken`.
2. كيف يفرض `ChunkPayload` مخطط `Pydantic v2` صارماً (`extra="forbid"`) يمنع تسلل حقول غير موثّقة إلى `Qdrant`.
3. كيف يحذف `upsert_document()` جميع النقاط القديمة للوثيقة عبر `FilterSelector` قبل إدراج المقاطع المحدّثة.

### المهمة 2 — تحليل أثر الترشيح المسبق وميزانية `HNSW` (10 دقائق)
شغّل المثال المحلي وراقب مخرج المقارنة بين التصفية اللاحقة والمسبقة لعميل `tenant_beta`، ثم راجع معادلة الذاكرة بين `float32` وتكميم `int8` عند مليون متجه ببُعد `768`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة التحدي `# TODO` (`search_active_tenant_policies`) في **القسم الثالث**:
1. استدعِ `qdrant_index.search(...)` بترشيح مسبق صارم يجمع `tenant_id` و`doc_type="security"` و`published_after=1_767_225_600` (سياسات `2026` فما بعد) مع `hnsw_ef=96`.
2. أعد قائمة معرّفات الوثائق الفريدة المرتّبة (`doc_id`) وتأكد من استبعاد `POL-ALPHA-SEC-LEGACY` وجميع وثائق `tenant_beta`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/vector_indexing_lab.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_vector_store_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال إلى المحطة 08

- [ ] تشغيل [`examples/vector_indexing_lab.py`](examples/vector_indexing_lab.py) ومراجعة إثبات تجويع التصفية اللاحقة وجدول `HNSW`.
- [ ] اجتياز جميع اختبارات [`tests/test_vector_store_checkpoint.py`](tests/test_vector_store_checkpoint.py) (`10/10`) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] القدرة على اختيار `Qdrant` أو `pgvector` أو `LanceDB` وفق متطلبات الاتساق والحجم وعزل المستأجرين.

[العودة إلى صفحة المحطة](README.md)
