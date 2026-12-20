# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الاسترجاع المتقدم وإعادة الترتيب

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء خط استرجاع ثنائي المراحل يجمع `BM25Okapi` (مع تطبيع عربي) و`QdrantClient(":memory:")` عبر `RRF (k=60)` ثم `Cross-Encoder Reranking` (`Cohere Rerank v2` عبر `httpx` + `respx`)، مع إثبات تحسن `NDCG@5` و`MRR` ضمن ميزانية كمون محددة.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند اجتياز جميع العتبات التالية آلياً في [`tests/test_retrieval_checkpoint.py`](tests/test_retrieval_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التطبيع العربي والأكواد** | `100% pass` | حذف التشكيل والتطويل (`\u0640`) وتوحيد الهمزات وتحويل `٦٠ ← 60` مع الإبقاء على `ERR_409` و`GH-300` سليمة |
| **تطبيع متجهات `numpy` و`Qdrant`** | `L2 norm == 1.0` | فهرسة المتجهات في `QdrantClient(":memory:")` بمسافة `Cosine` واسترجاع المرادف العربي `D05` في المرتبة الأولى |
| **عزل الصلاحيات (`tenant_acl`)** | `0 leaks` | منع ظهور الوثيقة المالية `D12` (`tenant_acl="finance"`) في `BM25` و`Qdrant` و`RRF` لصلاحية `public` |
| **التكامل الهجين (`RRF`)** | `NDCG@5 > single-stage` | تفوق `Stage-1 Hybrid RRF` على كل من `BM25-Only` و`Dense-Only` معاً |
| **كسب المرحلة الثانية (`Cross-Encoder`)** | `NDCG@5 & MRR > RRF` | تفوق `Stage-2` بصرامة على `Stage-1 RRF` عبر معالجة المشتت اللفظي (`D07` مقابل `D08`) والتحقق من عقد `POST /v2/rerank` عبر `respx` |
| **حماية ميزانية الكمون (`SLA`)** | `p95 <= 150ms` ورفض `pool > 50` | رفض أي `candidate_pool_size` يتجاوز السقف المسموح ورصد تجاوز الميزانية بدقة عند تشديد `latency_budget_ms` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة محرك المرحلة الأولى وعزل `tenant_acl` (10 دقائق)
افحص [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) و[`examples/fixtures/retrieval_benchmark.json`](examples/fixtures/retrieval_benchmark.json)، وتأكد من الآتي:
1. كيف يفشل `BM25-Only` في الاستعلام `Q2` (مرادف عربي خالص) و`Q3` (استعلام إنجليزي لوثيقة عربية)، بينما ينجح `Dense-Only` داخل `Qdrant`.
2. كيف يتفوق `BM25-Only` على `Dense-Only` في استعلام رمز الخطأ `Q1` (`ERR_409`).
3. كيف يحفظ `TwoStageHybridRetriever` فهرس `BM25Okapi` مستقلاً لكل `tenant_acl` بالتوازي مع `Filter` في `Qdrant`.

### المهمة 2 — تحليل أثر `Cross-Encoder` وميزانية `candidate_pool_size` (10 دقائق)
راجع الدالتين `CohereRerankV2Client.rerank()` و`run_two_stage_benchmark()`، ثم تحقق من الآتي:
1. في الاستعلام المشتت `Q4` (`شهادات TLS كل 30 يوماً`)، تضع المرحلة الأولى `RRF` الوثيقة المشتتة `D07` في المرتبة الأولى، بينما يرفع `Cross-Encoder` الوثيقة الدقيقة `D08` إلى المرتبة الأولى بدرجة `0.9684`.
2. تحقق من أن رفع `candidate_pool_size` من `8` إلى `20` يرفع زمن `Stage-2` خطياً وفق معادلة ميزانية الكمون، وأن طلب `candidate_pool_size = 100` يُرفض فوراً لحماية الخدمة.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل الدالة `build_custom_rerank_challenge()` في **القسم 4 (`# TODO`)**:
1. أنشئ وثيقة جديدة `D13` (`RetrievalDocument`) تغطي سياسة مهلة الطلبات (`Timeout Policy`) بصلاحية `tenant_acl="public"`، وأخرى مقيّدة `D14` بصلاحية `tenant_acl="security"`.
2. ابنِ `TwoStageHybridRetriever` محدثاً يضم الوثيقتين، وتأكد أن الاستعلام بصلاحية `public` يسترجع `D13` ولا يسرب `D14` أبداً.
3. مرر نتائج `Stage-1 RRF` إلى `CohereRerankV2Client(force_offline=True)` واحسب `compute_ndcg_at_k` و`compute_mrr` للنتيجة النهائية.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وتحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/hybrid_rrf_reranker.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_retrieval_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `11`

- [ ] تشغيل [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) والتأكد من تحسن `NDCG@5` و`MRR` عبر المراحل الأربع.
- [ ] اجتياز جميع اختبارات [`tests/test_retrieval_checkpoint.py`](tests/test_retrieval_checkpoint.py) بنسبة `100%` خلال أقل من `5` ثوانٍ.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) واختبار عزل `tenant_acl` وقياس `NDCG@5`.
- [ ] استيعاب متى لا نحتاج إضافة `Cross-Encoder Reranker` وكيف نضبط `candidate_pool_size` لحماية `p95 SLA`.

[العودة إلى صفحة المحطة](README.md)
