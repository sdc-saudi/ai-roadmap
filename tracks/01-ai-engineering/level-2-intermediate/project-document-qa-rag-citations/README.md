[المحطة السابقة: خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات](../08-rag-pipelines-and-citations/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المتقدم](../../level-3-advanced/README.md)

# مشروع المستوى المتوسط — نظام سؤال وجواب على المستندات مع استشهادات (`Document Q&A RAG Service`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المشروع الختامي للمستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **12 ساعة (`720` دقيقة)** (`2 س` تصميم العقود ومعمارية العزل + `4 س` بناء حزمة `FastAPI` و`Qdrant` و`BM25` + `3 س` مدقق الاستشهادات والأرقام وحالات الحافة + `3 س` بوابة التقييم الذهبي `14` حالة والتوثيق) |
| **المتطلبات السابقة** | جميع محطات المستوى المتوسط (`05`، `05b`، `06`، `07`، `08`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `qdrant-client>=1.12`، `rank-bm25>=0.2.2`، `httpx>=0.27`، `respx>=0.21`، `numpy>=1.26`، `pytest-asyncio` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/rag_qa_pkg/`](starter/rag_qa_pkg/) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [AWS Certified Generative AI Developer – Professional (AIP-C01)](https://aws.amazon.com/certification/certified-generative-ai-developer-professional/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

عندما تبني شركة خدمة أسئلة وأجوبة داخلية فوق سياسات الأمان والفوترة واتفاقيات مستوى الخدمة والامتثال لنظام `PDPL` عبر عدة مستأجرين (`Multi-Tenant Enterprise Knowledge Base`)، فإن أي اختصار تعليمي يصبح ثغرة إنتاجية خطيرة. يدمج هذا المشروع كل طبقات المستوى المتوسط في خدمة `FastAPI` حقيقية متعددة الوحدات داخل [`starter/rag_qa_pkg/`](starter/rag_qa_pkg/):

1. **فهرسة هجينة معزولة بالمستأجرين عند الإقلاع (`app.py` + `retriever.py`):** تُحمّل دورة حياة `FastAPI lifespan` قاعدة معارف من **`24` مقطعاً ثنائي اللغة (عربي وإنجليزي)** موزّعة عبر `4` مستأجرين (`public_org` و`tenant_riyadh` و`tenant_jeddah` و`finance_internal`) و`5` فئات مستندات، وتفهرسها في **`QdrantClient(":memory:")`** مع معاملات `HNSW` وبالتوازي في **`BM25Okapi`** مع تطبيع عربي كامل، ثم تدمج النتائج عبر **`Reciprocal Rank Fusion`** مع ترشيح مسبق صارم لحقل `tenant_id`.
2. **بوابة الدليل قبل التوليد (`Pre-Generation Evidence Gate`):** إذا لم تُعد مرحلة الاسترجاع أي مقطع مصرح به فوق العتبة (سؤال خارج النطاق أو محاولة وصول لبيانات مستأجر آخر)، تمتنع الخدمة فوراً (`abstained=True`) دون استدعاء المزوّد اللغوي مطلقاً (`provider_invoked=False`)، مما يمنع الهلوسة ويوفر كلفة الاستدلال.
3. **مدقق برمجي متعدد الطبقات للاستشهادات والأرقام (`verifier.py`):** يرفض أي وسم استشهاد سطري مختلق مثل `[POL-99]` أو `[POL-88]`، وأي اقتباس مبدّل بين مقطعين (`Quote Swap`)، وأي انحراف رقمي (`30` مقابل `60`، أو `و99.94%` مقابل `99.95%`، أو الأرقام الهندية `٦٠`)، مع **حماية المعرّفات (`ID-Safe Numeric Grounding`)** حتى لا يُثير ذكر `POL-02` أو `KB-02` أو `ERR-409` أو `AES-256` داخل نص الادعاء أي إنذار كاذب.
4. **بوابة التقييم الذهبي غير المتزامنة (`evaluator.py` + `golden_qa_eval.jsonl`):** تشغّل `14` حالة ذهبية ثنائية اللغة مباشرةً فوق تطبيق `FastAPI` عبر `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` لفرض بوابات `Hit@3 >= 0.90` و`Citation Precision == 1.00` و`Abstention Accuracy == 1.00` و`Tenant Isolation == 1.00`.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ خدمة RAG هجينة مع مخزن متجهات وبوابة تحقق إذا كانت وثائقك عبارة عن دليل واحد صغير ثابت (`< 100K` رمز) لا يخضع لعزل صلاحيات متعدد المستأجرين؛ في تلك الحالة يكفي تمرير الدليل الكامل داخل نافذة السياق الطويلة مع `Prompt Caching`. أما مع تعدد المستأجرين، والتحديث المستمر للسياسات، ومتطلبات التدقيق الصارمة على الاستشهادات والأرقام، فإن هذه المعمارية هي الحد الأدنى الإنتاجي المقبول.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    REQ["POST /v1/qa (query + tenant_id)"] --> RET["HybridTenantRetriever<br/>Qdrant Pre-Filter + Arabic BM25 + RRF"]
    RET --> GATE{"Retrieved Evidence > 0?"}
    GATE -- "No (OOD / Unauthorized)" --> ABS["Safe Abstention<br/>(provider_invoked=False)"]
    GATE -- "Yes" --> LLM["Dual-Mode Async Provider<br/>(OpenAI Responses / respx VCR)"]
    LLM --> VER["4-Layer Verifier<br/>(Inline Tags + ID + Quote + ID-Safe Numbers)"]
    VER -- "Violation & fail_closed=True" --> SAFE["Fail-Closed Abstention + Audit Code"]
    VER -- "Violation & fail_closed=False" --> E422["HTTP 422 Verification Error"]
    VER -- "Pass" --> OUT["QAResponseEnvelope (verified=True)"]
```

### مقاييس بوابة القبول (`Golden Eval Gate`)

$$\text{Hit@}3 = \frac{1}{N_{\text{ans}}} \sum_{i=1}^{N_{\text{ans}}} \mathbb{I}\!\left(d_i^* \in \text{Top-}3_i\right), \qquad \text{MRR} = \frac{1}{N_{\text{ans}}} \sum_{i=1}^{N_{\text{ans}}} \frac{1}{\text{rank}(d_i^*)}$$

$$\text{Citation Precision} = \frac{|\text{Verified Claims with Grounded Quote, Tag \& Numbers}|}{|\text{Total Emitted Claims}|} = 1.00$$

---

## التوصية الإنتاجية الافتراضية (أواخر 2026)

| الطبقة | الخيار الافتراضي في الحزمة | سبب الاختيار الهندسي |
| :--- | :--- | :--- |
| **طبقة الخدمة** | `FastAPI` + `lifespan` + `httpx.AsyncClient` | تحميل الفهارس مرة واحدة عند الإقلاع مع اختبار حتمي عبر `ASGITransport` |
| **الاسترجاع الهجين** | `QdrantClient` (`HNSW` + `Filter`) + `BM25Okapi` (تطبيع عربي) + `RRF` | يلتقط المرادفات العربية والأكواد الدقيقة (`ERR-409`) مع عزل مستأجرين مسبق |
| **التوليد والعقود** | `Pydantic v2` (`extra="forbid"`) + `OpenAI Responses API` / `respx` VCR | فرض مخطط صارم للادعاءات والاقتباسات واختبار طبقة `HTTP` الفعلية في `CI` |
| **التحقق البرمجي** | مدقق 4 طبقات + استخراج أرقام آمن ضد المعرّفات (`ID-Safe`) | منع تمرير أي استشهاد مختلق أو اقتباس مبدّل أو رقم محرّف للمستخدم النهائي |

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي داخل الحزمة |
| :--- | :--- | :--- | :--- |
| **1. تسرب وثائق بين المستأجرين** | عميل `public_org` يحصل على فقرة من `finance_internal` | نسيان فرض `tenant_id` على أحد مساري البحث (`Qdrant` أو `BM25`) | تطبيق قناع `tenant_id` المسبق في كل من `Qdrant Filter` و`BM25` داخل `HybridTenantRetriever` |
| **2. إنذار رقمي كاذب على `POL-02`** | رفض إجابة صحيحة لمجرد ذكر `POL-02` أو `KB-02` داخل الادعاء | استخراج الأرقام عبر `\d+` دون حذف المعرّفات المركّبة أولاً | إزالة المعرّفات المعروفة و`ALPHANUM_ID_RE` داخل `extract_grounded_numbers()` |
| **3. استدعاء النموذج رغم غياب الدليل** | كلفة غير مبررة وهلوسة على أسئلة خارج النطاق | غياب بوابة امتناع قبل استدعاء `provider.generate_grounded()` | إرجاع امتناع فوري (`provider_invoked=False`) عند عودة `retrieved == []` |
| **4. وسم استشهاد سطري وهمي `[POL-88]`** | الادعاءات سليمة لكن النص النهائي يحوي `[POL-88]` غير مسترجع | فحص مصفوفة `claims` فقط وإهمال فحص نص `answer` | فحص كل وسوم `INLINE_CITATION_RE` داخل `answer` ضد المقاطع المسترجعة |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

تعمل الحزمة في [`starter/`](starter/) بوضعين صريحين:
- **الوضع الحتمي (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل في [`starter/fixtures/recorded_qa_cassette.json`](starter/fixtures/recorded_qa_cassette.json) عبر `respx.MockRouter` لتشغيل الخدمة الكاملة واختبار الحالات الذهبية الأربع عشرة (`14`) والهجمات التضليلية دون أي مفتاح API.
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` من `google.colab.userdata` أو متغيرات البيئة ويرسل طلبات غير متزامنة فعلية عبر `httpx.AsyncClient` إلى `OpenAI Responses API` و`/v1/embeddings`.

```bash
# 1. تشغيل بوابة التقييم الذهبي لعدد 14 حالة ثنائية اللغة عبر FastAPI ASGI
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m rag_qa_pkg.cli --eval

# 2. تشغيل حزمة اختبارات قبول المشروع الكاملة (11 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **الفهرسة الهجينة وعزل المستأجرين (`Qdrant` + `BM25`)** | 25% | فهرسة `24` مقطعاً ثنائي اللغة، نجاح المرادفات العربية والأكواد (`ERR-409`)، ومنع التسرب بين المستأجرين بنسبة `100%` |
| **خدمة `FastAPI` ودورة الحياة وبوابة الامتناع** | 25% | مساري `GET /health` و`POST /v1/qa` عبر `ASGITransport`، والامتناع الفوري دون استدعاء المزوّد (`call_count == 0`) |
| **مدقق الاستشهادات والأرقام الآمن ضد المعرّفات** | 25% | رفض `[POL-99]` و`[POL-88]` وتبديل الاقتباس والانحراف الرقمي (`30->60` و`و99.94%` و`٦٠`) دون إنذار كاذب على `POL-02` |
| **بوابة التقييم الذهبي (`14` حالة) وهندسة الحزمة** | 25% | تحقيق `Hit@3 == 1.0` و`MRR == 1.0` و`Citation Precision == 1.0` و`Tenant Isolation == 1.0` مع `starter/pyproject.toml` نظيف |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [AWS Certified Generative AI Developer – Professional (AIP-C01)](https://aws.amazon.com/certification/certified-generative-ai-developer-professional/) — الشهادة المهنية المقترحة المرتبطة ببناء وتقييم وتأمين أنظمة RAG الإنتاجية.
- [FastAPI — Lifespan Dependencies](https://fastapi.tiangolo.com/advanced/lifespan/) — إدارة دورة حياة فهارس `Qdrant` ومجمع اتصالات `httpx.AsyncClient` عند الإقلاع والإغلاق.
- [FastAPI — Async Tests (HTTPX ASGITransport)](https://fastapi.tiangolo.com/advanced/async-tests/) — اختبار مسارات الخدمة غير المتزامنة حتمياً داخل `pytest-asyncio`.
- [Anthropic — Contextual Retrieval in AI Systems](https://www.anthropic.com/research/contextual-retrieval) — مرجع الترويسات السياقية والبحث الهجين (`BM25` + `Dense` + `RRF`).
- [Qdrant Documentation — Payload Filtering](https://qdrant.tech/documentation/search/filtering/) — الترشيح المسبق الصارم لعزل المستأجرين (`tenant_id`) والفئات.
- [Pydantic v2 — Validators & Strict Schemas](https://docs.pydantic.dev/latest/concepts/validators/) — بناء الثوابت البرمجية للاستشهاد والامتناع الصريح.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — اختبار عقود `HTTP` الحقيقية بأشرطة مسجلة دون كلفة في `CI`.
- [Ragas — RAG Evaluation Framework Docs](https://docs.ragas.io/en/stable/) — مرجع مقاييس جودة الاسترجاع والأمانة للمصدر في الإنتاج.

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات (`11/11`) بنسبة `100%`.
- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m rag_qa_pkg.cli --eval` والتحقق من `gate_passed: true`.
- [ ] توثيق التوسع الشخصي (إضافة مستأجر خامس أو طبقة Cross-Encoder Reranking) داخل مستودع GitHub خاص.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[المحطة السابقة: خطوط الاسترجاع المعزز للتوليد (RAG) وتوثيق الاستشهادات](../08-rag-pipelines-and-citations/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المستوى المتقدم](../../level-3-advanced/README.md)
