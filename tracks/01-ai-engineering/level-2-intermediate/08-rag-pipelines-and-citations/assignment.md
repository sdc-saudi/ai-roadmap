# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | خطوط RAG وتوثيق الاستشهادات

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء خط **Hybrid RAG** (`BM25` + `Qdrant` + `RRF`) مع مخطط `Pydantic v2` صارم ومدقق استشهادات متعدد الطبقات يجتاز كافة الاختبارات العدائية آلياً عبر `pytest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء العتبات التالية آلياً في [`tests/test_rag_checkpoint.py`](tests/test_rag_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **`Hit@3` ثنائي اللغة** | `>= 0.85` | استرجاع المقطع الصحيح على استعلامات عربية وإنجليزية مختلطة ومرادفات عربية (`تجميد الحساب` ← `إيقاف الاشتراك`) وأكواد دقيقة (`ERR_409`) |
| **`Citation Precision`** | `== 1.00` | رفض `100%` من الاستشهادات المختلقة (`doc_99`)، والاقتباسات المبدّلة بين المقاطع، وتبديل الأرقام (`30` مقابل `60`، `45%` مقابل `90%`، `و99.94%` مقابل `99.95%`) |
| **صفر إنذارات كاذبة للمعرفات** | `0 false positives` | السماح بذكر معرف المقطع الصالح (`KB-02` أو `[KB-02]` أو `ERR-409`) داخل `claim.statement` دون إثارة خطأ `numeric_mismatch` على الرقم `02` |
| **`Abstention Accuracy`** | `== 1.00` | امتناع فوري (`abstained=True` و`claims=[]`) على الاستعلامات خارج النطاق (`cos == 0.0`) دون استدعاء النموذج اللغوي مطلقاً |
| **عزل الصلاحيات (`RBAC`)** | `100% isolated` | منع تسرب المقطع المقيّد `KB-08` (`tenant_acl="finance"`) عند الاستعلام بصلاحية `tenant_acl="public"` عبر ترشيح `Qdrant` |
| **زمن التنفيذ دون اتصال** | `< 5s` | تشغيل حزمة `pytest` كاملة حتمياً دون أي تحميل شبكي لنماذج خارجية |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة الاسترجاع الهجين وترويسات السياق (10 دقائق)
افحص [`examples/rag_pipeline.py`](examples/rag_pipeline.py) و[`examples/fixtures/kb_corpus.json`](examples/fixtures/kb_corpus.json)، وتأكد من الآتي:
1. تطبيق التطبيع العربي (`normalize_bilingual`) لإزالة التشكيل والتطويل وتوحيد الهمزات وتحويل الأرقام العربية الهندية (`٠–٩`) إلى أرقام ASCII (`0–9`).
2. حقن ترويسة السياق (`KnowledgeChunk.contextual_text`) قبل الفهرسة في كل من `BM25Okapi` و`QdrantClient(":memory:")`.
3. تطبيق ترشيح `tenant_acl` متزامناً على `BM25` و`Qdrant` (`Filter` / `FieldCondition`).

### المهمة 2 — التحقق من مدقق الاستشهادات متعدد الطبقات والاختبارات العدائية (15 دقيقة)
راجع الدالة `verify_grounded_response()` و`extract_grounded_numbers()` في [`examples/rag_pipeline.py`](examples/rag_pipeline.py)، ثم شغّل وتحقق من تغطية الحالات العدائية الخمس التالية:

| الحالة الاختبارية | المدخل العدائي | السلوك المطلوب |
| :--- | :--- | :--- |
| **1. معرف مختلق (`[doc_99]`)** | `chunk_id="doc_99"` غير موجود في المقاطع المسترجعة | رفع `CitationVerificationError` بالرمز `fabricated_chunk_id` |
| **2. تبديل الاقتباس (`Quote Swap`)** | `chunk_id="KB-02"` مع اقتباس حقيقي منسوخ من `KB-03` | رفع `CitationVerificationError` بالرمز `ungrounded_quote` |
| **3. انحراف رقمي صريح أو نسبة مئوية** | استبدال `30` بالرقم `60` أو `45%` بالنسبة `90%` أو `99.95%` بالصيغة `و99.94%` أو `٦٠` | رفع `CitationVerificationError` بالرمز `numeric_mismatch` |
| **4. الامتناع الآمن (`Fail-Closed`)** | تفعيل `fail_closed_on_violation=True` عند حدوث انتهاك تحقق | إرجاع `abstained=True` و`claims=[]` و`abstention_reason="verification_failed:..."` |
| **5. اختبار عدم الانحدار للمعرفات** | ذكر `KB-02` أو `[KB-02]` أو `AES-256` داخل `claim.statement` مع أرقام صحيحة | اجتياز التحقق بنجاح دون خطأ كاذب على `02` أو `256` |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أضف مقطعاً جديداً ثنائي اللغة `KB-09` (مثلاً: سياسة حدود حجم المرفقات أو تدوير شهادات TLS) بترويسة سياقية سليمة.
2. اختبر استرجاعه عبر `HybridQdrantRetriever` ثم اكتب استجابة `GroundedRAGResponse` سليمة وأخرى تحتوي على رقم محرّف للتأكد من نجاح المدقق في قبول الأولى ورفض الثانية.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rag_pipeline.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_rag_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `09`

- [ ] تشغيل [`examples/rag_pipeline.py`](examples/rag_pipeline.py) محلياً والتحقق من ظهور شعار الوضع الصريح (`MODE=OFFLINE_TEST_CASSETTE` أو `MODE=LIVE_API`).
- [ ] اجتياز جميع اختبارات [`tests/test_rag_checkpoint.py`](tests/test_rag_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومقارنة نتائج `BM25` مقابل `Dense` مقابل `RRF`.
- [ ] التحقق من أن أي ادعاء غير موثّق أو يحمل رقماً محرّفاً يُرفض قبل عرضه للمستخدم النهائي.

[العودة إلى صفحة المحطة](README.md)
