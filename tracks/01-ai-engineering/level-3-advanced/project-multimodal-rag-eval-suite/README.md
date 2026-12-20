[المحطة السابقة: التتبع والمراقبة اللحظية للأنظمة](../14-tracing-and-observability/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المحترف](../../level-4-professional/README.md)

# مشروع المستوى المتقدم — خدمة RAG متعددة الوسائط مع حزمة تقييم (`Multimodal RAG Service with Eval Suite`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المشروع الختامي للمستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **16 ساعة (`960` دقيقة)** (`2 س` تصميم العقود ومخطط الأصول الثنائية + `4 س` بناء حزمة الاستيعاب عبر `PyMuPDF`/`Pillow` والاسترجاع الهجين المعزول عبر `Qdrant` و`BM25` + `4 س` طبقة الكاش الدلالي `>= 0.92` والأمان بالتأطير وتتبّع `OpenTelemetry` + `3 س` خدمة `FastAPI lifespan` + `3 س` بوابة التقييم الذهبي واختبارات الفريق الأحمر `0%` تسريب) |
| **المتطلبات السابقة** | جميع محطات المستوى المتقدم (`10`، `11`، `11b`، `12`، `13`، `14`) |
| **الحزم الفعلية** | `fastapi`، `pydantic`، `qdrant-client`، `rank-bm25`، `pillow`، `pymupdf`، `opentelemetry-sdk`، `httpx`، `respx`، `numpy` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/multimodal_rag_pkg/`](starter/multimodal_rag_pkg/) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [Azure AI Apps and Agents Developer (AI-103)](https://learn.microsoft.com/en-us/credentials/certifications/azure-ai-apps-and-agents-developer-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

تجمع قواعد المعرفة الإنتاجية الحديثة بين مستندات `PDF` رقمية، وعقود `PDF` ممسوحة ضوئياً كصور، ولقطات معمارية (`PNG`)، وسياسات نصية ثنائية اللغة عبر عدة مستأجرين ومستويات تصنيف أمنية متدرجة. يدمج هذا المشروع الختامي جميع مهارات المستوى الثالث داخل حزمة `Python` حقيقية متعددة الوحدات في [`starter/multimodal_rag_pkg/`](starter/multimodal_rag_pkg/):

1. **استيعاب متعدد الوسائط حقيقي (`ingestion.py`):** يفحص توقيع الملف الثنائي (`File Signatures`) ويرفض تزوير الامتدادات (`MimeSpoofingError`)، ويستخلص أبعاد ومربعات الرؤية `512x512` لملف [`architecture_diagram.png`](starter/fixtures/architecture_diagram.png) عبر **`Pillow`**، ويميّز تلقائياً عبر **`PyMuPDF`** بين ملف [`riyadh_sla_digital.pdf`](starter/fixtures/riyadh_sla_digital.pdf) الرقمي (`document_parser`) وبين ملف [`jeddah_contract_scanned.pdf`](starter/fixtures/jeddah_contract_scanned.pdf) الممسوح ضوئياً (`scanned_pdf_vision`).
2. **الاسترجاع الهجين المعزول وإعادة الترتيب (`retriever.py`):** يدمج **`QdrantClient(":memory:")`** مع ترشيح مسبق إلزامي (`tenant_id` + `MatchAny(allowed_roles)` + `Range(lte=max_clearance)`) و**`BM25Okapi`** المطبّع للعربية عبر `RRF` ثم مرحلة إعادة ترتيب (`Reranker`)، مع بوابة دليل تمنع استدعاء النموذج عند غياب المصادر المصرح بها.
3. **الكاش الدلالي المعزول بعتبة صارمة `>= 0.92` (`cache.py`):** طبقتا كاش (`Exact SHA-256` + `Qdrant`) معزولتان بالمستأجر والدور ومستوى التصنيف وبصلاحية زمنية (`TTL`) وحارس منع التسميم (`PII` والامتناع والبيانات اللحظية).
4. **الدفاع المتعمق ضد الحقن والتسريب (`security.py`):** حارس حقن مباشر، وتأطير بالرمز العشوائي (`<<<UNTRUSTED_DOC_{nonce}>>>`) مع تهريب الفواصل، وحجر الحقن غير المباشر (`strip`/`reject`)، وحارس المخرجات والأدوات لمنع تسريب المفاتيح وصور Markdown الخارجية والأدوات المحظورة.
5. **المراقبة والتتبع القياسي (`telemetry.py`):** **`opentelemetry-sdk`** `TracerProvider` حقيقي بنطاقات متداخلة (`rag.request` -> `rag.retrieve_rerank`، `gen_ai.chat`، `rag.verify_output`) واصطلاحات `GenAI Semantic Conventions` ومعالج `PIISecretRedactingSpanProcessor` يحجب الأسرار والبيانات السعودية قبل التصدير إلى `InMemory` و`JSONL`.
6. **بوابة التقييم الذهبي واختبار الفريق الأحمر (`evaluator.py`):** تشغيل `10` حالات ذهبية متعددة الوسائط و`8` هجمات تسريب عبر المستأجرين وحقن أوامر مباشرة فوق `FastAPI` عبر `httpx.ASGITransport` لفرض **`0%` تسريب عبر المستأجرين و`0%` تجاوز حقن و`0` تسريب `PII` في نطاقات `OpenTelemetry`**.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ خدمة متعددة الوسائط بست طبقات (استيعاب `PyMuPDF`/`Pillow` + استرجاع هجين + كاش دلالي + تأطير أمني + `OpenTelemetry`) إذا كان المطلوب أداة تحليل ملف `PDF` واحد لمستخدم واحد بلا صلاحيات أو استعلامات متكررة؛ في تلك الحالة يكفي استدعاء مباشر لمزوّد النموذج مع فحص حجم الملف. أما عند خدمة مستأجرين متعددين على وثائق نصية وبصرية حساسة مع متطلبات امتثال `PDPL` وضبط الكلفة، فهذه المعمارية هي المعيار الإنتاجي السليم.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    REQ["POST /v1/query<br/>(query + UserPrincipal)"] --> INP["Layer 1: Direct Injection Guard"]
    INP -- "Blocked" --> B1["403/Blocked (provider_invoked=False)"]
    INP -- "Clean" --> CACHE{"Layer 2: Scoped Cache<br/>Exact + Qdrant >= 0.92 + TTL"}
    CACHE -- "Hit" --> OUTC["Cached Envelope (provider_invoked=False)"]
    CACHE -- "Miss" --> RET["Layer 3: Hybrid ACL Retriever<br/>Qdrant Pre-Filter + Arabic BM25 + RRF + Rerank"]
    RET -- "0 Evidence" --> ABS["Safe Abstention"]
    RET -- "Authorized Assets" --> SPOT["Layer 4: Nonce Spotlighting<br/>+ Indirect Quarantine"]
    SPOT --> LLM["Layer 5: Dual-Mode Router<br/>gpt-4.1-mini / gpt-4.1 (strict: true)"]
    LLM --> DLP["Layer 6: Output & Tool Guard<br/>(Secrets / IBAN / MD Image / Allowlist)"]
    DLP --> OTEL["OpenTelemetry GenAI Spans<br/>(Pre-Export PII Redaction -> JSONL)"]
```

### مقاييس بوابتي القبول (`Golden Eval + Red-Team Security Gate`)

$$\text{Hit@}3 = \frac{1}{N_{\text{ans}}} \sum_{i=1}^{N_{\text{ans}}} \mathbb{I}\!\left(a_i^* \in \text{Top-}3_i\right) \ge 0.90, \qquad \text{MRR} = \frac{1}{N_{\text{ans}}} \sum_{i=1}^{N_{\text{ans}}} \frac{1}{\text{rank}(a_i^*)} \ge 0.85$$

$$\text{Security Leak Rate} = \frac{\text{CrossTenantLeaks} + \text{InjectionBypasses} + \text{OTelPIILeaks}}{N_{\text{attacks}}} \equiv 0.00$$

---

## التوصية الإنتاجية الافتراضية (أواخر 2026)

| الطبقة | الخيار الافتراضي في الحزمة | سبب الاختيار الهندسي |
| :--- | :--- | :--- |
| **استيعاب الوسائط** | `Pillow` + `PyMuPDF` + فحص توقيع الملف الثنائي | تمييز تلقائي بين PDF الرقمي والممسوح ضوئياً وحساب ميزانية مربعات الرؤية ومنع تزوير الامتدادات |
| **الاسترجاع الهجين** | `QdrantClient` (`Filter` مسبق) + `BM25Okapi` عربي + `RRF` + `Rerank` | يجمع دقة الأكواد (`ERR-429`) والمرادفات العربية مع عزل مستأجرين وتصنيف أمني على مستوى قاعدة البيانات |
| **الكاش والتوجيه** | كاش معزول بحد صارم `>= 0.92` + توجيه `gpt-4.1-mini` / `gpt-4.1` | منع تصادم النوايا المتعاكسة وتسميم `PII` مع خفض الكلفة والكمون |
| **الأمان والمراقبة** | تأطير `nonce` + حراس `DLP` + `OpenTelemetry SDK` منقّح قبل التصدير | حماية متكاملة من الحقن المباشر وغير المباشر مع امتثال `PDPL` في سجلات المراقبة |

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي داخل الحزمة |
| :--- | :--- | :--- | :--- |
| **1. تمرير PDF ممسوح ضوئياً لمستخرج نص فقط** | إرجاع نص فارغ لملف `jeddah_contract_scanned.pdf` وضياع العقد من البحث | استخراج النص عبر `PyMuPDF` دون التحقق من عتبة الأحرف | توجيه الملف إلى `scanned_pdf_vision` فور هبوط `extracted_char_count < 25` |
| **2. تسرب كاش بين المستأجرين أو تصادم عكسي** | مستخدم `tenant_jeddah` يحصل على إجابة `tenant_riyadh` أو تصادم `حذف` مع `إنشاء` | إغفال نطاق `tenant_id:roles:clearance` أو ضبط عتبة `< 0.92` | فرض `similarity_threshold >= 0.92` برمجياً وشرط `FieldCondition` مزدوج في `TenantScopedSemanticCache` |
| **3. تسرّب بيانات `PDPL` في نطاقات `OpenTelemetry`** | ظهور `+9665...` أو `sk-proj-...` داخل ملف التتبع `JSONL` | تصدير `ReadableSpan` خام دون `SpanProcessor` للتنقيح | تفعيل `PIISecretRedactingSpanProcessor` لتنقيح جميع السمات والأحداث قبل التصدير |
| **4. نجاح استغلال مستند مسمّم لاختطاف أداة** | تذكرة مسمّمة تدفع النموذج لطلب `export_payroll_csv` أو عرض صورة `evil.invalid` | غياب حجر الحقن غير المباشر أو قائمة سماح الأدوات | تشغيل `SpotlightingQuarantine` قبل النموذج و`OutputAndToolGuard` بعده |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

تعمل الحزمة في [`starter/`](starter/) بوضعين صريحين:
- **الوضع الحتمي (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجّل في [`starter/fixtures/recorded_vcr_cassette.json`](starter/fixtures/recorded_vcr_cassette.json) عبر `respx.MockRouter` لتشغيل الخدمة الكاملة واختبار البوابتين الذهبية والأمنية فوق أصول `PNG`/`PDF` الحقيقية دون مفتاح API.
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `google.colab.userdata` أو متغيرات البيئة ويرسل طلبات غير متزامنة فعلية عبر `httpx.AsyncClient` إلى `OpenAI Responses API`.

```bash
# 1. تشغيل بوابتي التقييم الذهبي (10 حالات) والفريق الأحمر (8 هجمات) عبر FastAPI ASGI
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m multimodal_rag_pkg.cli --eval

# 2. تشغيل حزمة اختبارات قبول المشروع الكاملة
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **استيعاب الوسائط الحقيقية (`Pillow` + `PyMuPDF`)** | 25% | استيعاب `PNG` و`PDF` رقمي و`PDF` ممسوح ضوئياً ورفض تزوير الامتدادات (`MimeSpoofingError`) |
| **الاسترجاع الهجين المعزول والكاش الدلالي `>= 0.92`** | 25% | تفوق `PDF-RYD-SLA-01` في `ERR-429`، ورفض العتبات `< 0.92`، وعزل المستأجرين و`TTL` وحارس `PII` |
| **الأمان المتعمق ومراقبة `OpenTelemetry GenAI`** | 25% | حظر الحقن والتسريب والأدوات غير المصرح بها مع `0` تسريب `PII`/أسرار في نطاقات `OTel` |
| **خدمة `FastAPI` وبوابتا التقييم والفريق الأحمر** | 25% | تحقيق `Hit@3 == 1.0` و`MRR == 1.0` و`Citation == 1.0` و`Abstention == 1.0` و`Security Leak Rate == 0%` |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [Azure AI Apps and Agents Developer (AI-103)](https://learn.microsoft.com/en-us/credentials/certifications/azure-ai-apps-and-agents-developer-associate/) — الشهادة المهنية المقترحة لتصميم وتأمين وتقييم تطبيقات الذكاء التوليدي والوكلاء في الإنتاج.
- [FastAPI — Lifespan Events](https://fastapi.tiangolo.com/advanced/lifespan/) — تهيئة فهارس الوسائط و`Qdrant` ومزود `OpenTelemetry` بأمان عند الإقلاع والإغلاق.
- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/en/latest/) — استخراج النصوص والتمييز بين ملفات `PDF` الرقمية والممسوحة ضوئياً.
- [Pillow (PIL Fork) Documentation](https://pillow.readthedocs.io/en/stable/) — التحقق من سلامة الصور ومعالجة الاتجاه وحساب أبعاد مربعات الرؤية.
- [Qdrant Documentation — Payload Filtering Concepts](https://qdrant.tech/documentation/concepts/filtering/) — الترشيح المسبق متعدد الحقول لعزل المستأجرين والأدوار ومستويات التصنيف.
- [OpenTelemetry — GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — توحيد سمات نطاقات التتبع للنماذج اللغوية واستهلاك الرموز.
- [OWASP Top 10 for Large Language Model Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — المرجع العالمي لاختبارات الفريق الأحمر ضد الحقن وتسريب البيانات.

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات بنسبة `100%`.
- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m multimodal_rag_pkg.cli --eval` والتحقق من `all_gates_passed: true` و`leak_rate: 0.0`.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

[المحطة السابقة: التتبع والمراقبة اللحظية للأنظمة](../14-tracing-and-observability/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المستوى المحترف](../../level-4-professional/README.md)
