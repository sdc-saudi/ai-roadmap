[المحطة السابقة: منتج وكيل ذكي متكامل](../20-end-to-end-agent-product/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

# مشروع تخرّج المستوى المحترف — وكيل إنتاجي محكوم مع سجلات تدقيق (`Governed Production Agent with Audit Logs`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — مشروع التخرّج الختامي للمستوى المحترف (`Level 4 Graduation Capstone`) |
| **بيئة التشغيل** | محلي أو داخل حاوية (`local_docker` — متعدد المراحل عبر `uv` ومستخدم غير جذري `appuser` وفحص صحة فعلي `/health`) |
| **الوقت الواقعي** | **18 ساعة (`1080` دقيقة)** (`3 س` خادم `FastMCP` وتثبيت البصمة `SHA-256` + `3 س` تتبع التلوث و`Spotlighting` و`SSRF` وسجن المسارات + `3 س` قاطع الدائرة و`Bulkhead` وإعادة المحاولة `tenacity` + `3 س` مخزن `SQLite WAL` للموافقات `HITL` ومفتاح الإيقاف الدائم + `3 س` تتبع `OpenTelemetry` وسجل `HMAC-SHA256` بتدوير `key_id` + `3 س` خدمة `FastAPI` والحاوية و`CI` و`17` اختبار قبول أحمر) |
| **المتطلبات السابقة** | جميع محطات المستوى المحترف (`16`، `17`، `18`، `19`، `19b`، `20`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `mcp>=1.12`، `opentelemetry-sdk>=1.28`، `pydantic>=2.9`، `tiktoken>=0.7`، `tenacity>=8.5`، `httpx>=0.27`، `respx>=0.21`، `pyyaml>=6.0`، `sqlite3` و`hmac` القياسية، `pytest>=8.0` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/agent-prod-ci.reference.yml`](starter/agent-prod-ci.reference.yml) · [`starter/governed_agent_pkg/`](starter/governed_agent_pkg/) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [NVIDIA-Certified Professional: Agentic AI (NCP-AAI)](https://www.nvidia.com/en-us/learn/certification/agentic-ai-professional/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق مشروع التخرّج

يمثّل هذا المشروع التتويج النهائي لمسار **الوكلاء الأذكياء (`05-agentic-ai`)**: تحويل الوكيل الذكي من نموذج تجريبي هش إلى **منصة إنتاجية محكومة ومعتمدة للتشغيل في القطاعات المنظّمة** (المصرفية، التقنية المالية، الصحة، والخدمات الحكومية) تواجه هجمات حقن الأوامر غير المباشر، وانجراف خوادم `MCP` (`Rug-Pull`)، وتسميم أوصاف الأدوات، ومحاولات `SSRF` والهروب من سجن الملفات، وانقطاعات المزوّدين الخارجيين، مع امتثال كامل لمتطلبات `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`.

تجمع الحزمة المعيارية [`starter/governed_agent_pkg/`](starter/governed_agent_pkg/) سبع ركائز إنتاجية فعلية خالية تماماً من المحاكيات الوهمية أو السجلات الزائفة:

1. **خادم `FastMCP` حقيقي وتثبيت سلسلة التوريد (`mcp_server.py` + `security.py`):** خادم `stdio` فعلي بمعاملات مسطّحة ووسوم `ToolAnnotations` ومورد `ops://policies/governance`، مقترناً بتثبيت `SHA-256` في [`starter/fixtures/pinned_manifest.json`](starter/fixtures/pinned_manifest.json) لكشف `MCP_RUG_PULL_DETECTED` وفاحص تسميم الأدوات (`MCP_TOOL_POISONING_DETECTED`).
2. **الأمن متعدد الطبقات (`security.py`):** تتبع التلوث التلقائي (`TaintedValue` و`tainted_format`) وفواصل `Spotlighting` عشوائية تمنع الملاحظات الخارجية من قيادة أدوات تعديلية (`TAINTED_CONTROL_FLOW_BLOCKED`)، وحماية `SSRF` عبر تثبيت عناوين `DNS/IP` وحظر `169.254.169.254` والشبكات الخاصة، وسجن مسارات معياري (`Path.resolve().is_relative_to`) يصد الروابط الرمزية، وتنقيح `SDAIA / PDPL` آمن للست عشري.
3. **الاعتمادية وعزل الأعطال (`resilience.py`):** آلة حالة `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) بساعة رتيبة قابلة للحقن، وعازل تزامن `DependencyBulkhead` (`asyncio.Semaphore`)، وإعادة محاولة عابرة عبر `tenacity` بخطاف انتظار غير متزامن قابل للحقن (صفر انتظار فعلي في الاختبارات).
4. **بوابة الموافقة الدائمة ومفتاح الإيقاف الطارئ فوق `SQLite WAL` (`hitl_killswitch.py`):** تعليق أي أداة تحمل `destructiveHint=True` بربط `SHA-256 TOCTOU` ومهلة `TTL` رتيبة، مع مفتاح إيقاف ديناميكي مستديم (`NORMAL -> DEGRADED_READ_ONLY -> FULL_HALT`) يوقف الكتابات الفورية والمنتظرة في `DEGRADED_READ_ONLY` مع إبقاء القراءات الآمنة متاحة.
5. **المراقبة القياسية وسجل التدقيق التشفيري (`audit_telemetry.py`):** `TracerProvider` حقيقي من `opentelemetry-sdk` يصدر شجرة نطاقات `gen_ai.*` منقّحة مسبقاً عبر `PDPLRedactingSpanProcessor`، وسجل `.jsonl` إلحاقي موقّع بخوارزمية `HMAC-SHA256` يدعم تدوير `key_id` ونقاط فحص `LedgerCheckpoint` وكشف التلاعب والحذف واقتطاع الذيل مع ثلاثية `acting_human_id -> delegating_agent_id -> tool_name`.
6. **الخدمة المعبّأة في حاوية وبوابة التكامل المستمر (`app.py` + `Dockerfile` + `agent-prod-ci.reference.yml`):** خدمة `FastAPI` بست نقاط نهاية (`/health` و`/ready` و`/v1/agent/run` و`/v1/approvals/{approval_id}/decision` و`/v1/ops/kill-switch` و`/v1/ops/audit/verify`)، مع حاوية `uv` متعددة المراحل تعمل بمستخدم غير جذري `appuser` وفحص صحة حقيقي عبر `urllib.request.urlopen`.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض كل هذه المنظومة (خادم `FastMCP` مثبّت البصمة، `SQLite WAL HITL`، مفتاح إيقاف طارئ، وحاوية إنتاجية بسجل `HMAC-SHA256`) على أداة تطوير داخلية للقراءة فقط لا تتصل بالإنترنت ولا تعدّل بيانات عملاء ولا تخضع لتدقيق تنظيمي؛ في تلك الحالة أبقِ المعمارية رشيقة بحدودها الدنيا. يصبح هذا المستوى من الحوكمة إلزامياً فور امتلاك الوكيل صلاحيات مالية أو تعديلية أو تعامله مع بيانات شخصية خاضعة لنظام `PDPL`.

---

## المعمارية الإنتاجية الشاملة

```mermaid
flowchart LR
    REQ["FastAPI /v1/agent/run<br/>(lifespan + /health + /ready)"] --> KS{"1. Persistent SQLite WAL<br/>Kill-Switch"}
    KS -- "FULL_HALT" --> HALT["Block Before LLM Spend"]
    KS -- "NORMAL / DEGRADED" --> RES["2. Bulkhead + CircuitBreaker<br/>+ tenacity + Dual-Mode LLM"]
    RES --> SEC{"3. Taint / Injection /<br/>SSRF / Workspace Jail"}
    SEC -- "Violation" --> BLK["SECURITY BLOCK"]
    SEC -- "Clean" --> MCP_PIN{"4. Pinned FastMCP Tool<br/>destructiveHint?"}
    MCP_PIN -- "Read-Only" --> EXEC1["5a. FastMCP stdio Call"]
    MCP_PIN -- "Destructive" --> HITL["5b. SQLite WAL HITL Gate<br/>(SHA-256 TOCTOU + Clock TTL)"]
    HITL -- "Approved & Not Frozen" --> EXEC2["6. FastMCP Disbursement"]
    HALT & BLK & EXEC1 & EXEC2 --> AUD["7. Redacted OTel Spans +<br/>HMAC-SHA256 JSONL Ledger (Key Rotation)"]
```

---

## التوصية الإنتاجية الافتراضية (أواخر 2026) والمعادلات الحاكمة

| الركيزة الإنتاجية | التوصية الافتراضية في المشروع | لماذا هي المعيار المعتمد؟ |
| :--- | :--- | :--- |
| **سلسلة توريد `MCP` وأمن البيانات** | تثبيت `SHA-256` لقائمة الأدوات + فاحص تسميم + تتبع تلوث + `Spotlighting` + `SSRF IP-Pinning` | يغلق هجمات `Rug-Pull` والحقن غير المباشر وتسرب بيانات الخادم السحابي (`169.254.169.254`) حتمياً |
| **الاعتمادية والطوارئ** | `CircuitBreaker` + `DependencyBulkhead` + `tenacity` + مفتاح إيقاف دائم في `SQLite WAL` | يمنع انهيار الخدمة عند تعطل المزوّد ويتيح التجميد الجزئي (`DEGRADED_READ_ONLY`) دون إسقاط القراءة |
| **الحوكمة والتدقيق** | `OpenTelemetry` (`gen_ai.*`) منقّح مسبقاً + سجل `HMAC-SHA256` بتدوير `key_id` ونقاط فحص `LedgerCheckpoint` | يضمن انعدام تسرب بيانات `PDPL` ويثبت رياضياً سلامة السجل ضد التلاعب والحذف واقتطاع الذيل |
| **التعبئة والنشر (`CI/CD`)** | حاوية `uv` متعددة المراحل عبر `USER appuser` + فحص `HEALTHCHECK` فعلي عبر `urllib` + بوابة اختبار أحمر في `CI` | يقلّص سطح هجوم الحاوية ويمنع وصول أي كسر أمني أو عقدي إلى بيئة الإنتاج |

### المعادلات الرياضية الحاكمة للمنصة

1. **مقياس توفّر الوكيل تحت حماية قاطع الدائرة والتشغيل المتدرّج (`Graceful Degradation Availability`):**
   عند حدوث اضطراب جزئي وتفعيل وضع `DEGRADED_READ_ONLY` بنسبة عمليات قرائية $\alpha \in [0,1]$، يظل النظام خادماً لكامل شريحة القراءة الآمنة بدلاً من السقوط الكامل:

$$A_{\text{degraded}} = \alpha \cdot A_{\text{read}} + (1 - \alpha) \cdot 0 = \alpha \cdot A_{\text{read}} \;\gg\; 0$$

2. **شرط السلامة التشفيرية الكاملة لسجل التدقيق متعدد المفاتيح (`Multi-Key Ledger & Checkpoint Invariant`):**
   يُقبل سجل التدقيق أمام المدقق الخارجي فقط إذا تطابقت جميع الروابط وتواقيع `HMAC-SHA256` لكل مفتاح دوّار $K_{\text{kid}_i}$ وطابق الرأس نقطة الفحص المنفصلة $\text{cp}$:

$$\text{AuditValid}(L, \text{cp}) \iff \forall i \in \{1,\dots,N\}:\; \Big(\text{seq}_i = i \;\land\; h_i = \text{SHA256}(P_i) \;\land\; \sigma_i = \text{HMAC}(K_{\text{kid}_i}, P_i \| h_i)\Big) \;\land\; \Big(N \ge N_{\text{cp}} \;\land\; h_{N_{\text{cp}}} = h_{\text{cp}}\Big)$$

---

## أعطال الإنتاج الشائعة التي تعالجها المنصة

| العطل الإنتاجي | كيف تكتشفه المنصة وتمنعه؟ |
| :--- | :--- |
| **1. تغيير صامت لوصف أداة `MCP` خارجية (`Rug-Pull`)** | يقارن `verify_mcp_manifest_pin()` بصمة `SHA-256` الحية أمام [`starter/fixtures/pinned_manifest.json`](starter/fixtures/pinned_manifest.json) ويوقف التشغيل برمز `MCP_RUG_PULL_DETECTED` |
| **2. اعتماد تذكرة `HITL` قديمة بعد تفعيل مفتاح الإيقاف** | يتحقق `decide_approval()` من حالة `Kill-Switch` لحظة الاعتماد ويرفض التنفيذ برمز `409 KILL_SWITCH_DEGRADED_READ_ONLY` |
| **3. انقطاع مزوّد النموذج وتعليق جميع خيوط الخدمة** | يعزل `DependencyBulkhead` التزامن ويفتح `CircuitBreaker` فور بلوغ عتبة الفشل ليعيد استجابة `CIRCUIT_OPEN` فورية دون انتظار |
| **4. هجوم `DNS Rebinding` نحو `10.0.0.5` أو `169.254.169.254`** | يثبّت `validate_outbound_url_ssrf()` العناوين المحلّلة ويرفض أي `IP` خاص أو محلي أو رابطي برمز `SSRF_BLOCKED` |
| **5. اقتطاع آخر سطرين من سجل التدقيق بعد الحادث** | يكشف `SignedGovernedAuditLedger.verify(checkpoint=cp)` النقص فوراً برمز `TAIL_TRUNCATION_DETECTED` |

---

## التشغيل والتحقق الآلي (`CLI` + `pytest`)

```bash
# 1. تشغيل العرض المتكامل فوق FastAPI وFastMCP stdio
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --offline

# 2. تشغيل بوابة الاختبار الأحمر (Prompt Injection + SSRF + Workspace Escape + MCP Poisoning)
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --redteam

# 3. التحقق من عقود Dockerfile و.dockerignore وملف CI YAML
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --check-contracts

# 4. تشغيل كامل حزمة اختبارات التخرّج (17 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **أمن `MCP` والتلوث و`SSRF` وسجن المسارات** | 25% | تثبيت `SHA-256` لخادم `FastMCP` وكشف `Rug-Pull` وتسميم الأدوات وصد الحقن و`SSRF` والروابط الرمزية |
| **الاعتمادية ومفتاح الإيقاف الدائم و`HITL`** | 25% | انتقال `CircuitBreaker` الكامل، عزل `Bulkhead`، إعادة محاولة `tenacity`، صمود `SQLite WAL` وصد `TOCTOU` و`TTL` |
| **المراقبة عبر `OTel` وسجل التدقيق `HMAC-SHA256`** | 25% | شجرة `gen_ai.*` خالية من `PII`/الأسرار، تدوير `key_id`، وكشف التلاعب والحذف واقتطاع الذيل |
| **الحاوية الإنتاجية وبوابة `CI` والتوثيق** | 25% | حاوية `uv` غير جذرية (`USER appuser`) بفحص `urllib` حقيقي، نظافة `.dockerignore` و`PyYAML CI` وصفر ملفات `.md` في `fixtures/` |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [NVIDIA-Certified Professional: Agentic AI (NCP-AAI)](https://www.nvidia.com/en-us/learn/certification/agentic-ai-professional/) — الشهادة الاحترافية الرسمية المقترحة بعد إتمام المستوى الرابع ومسار الوكلاء الأذكياء.
- [Official MCP Python SDK (`modelcontextprotocol/python-sdk`)](https://github.com/modelcontextprotocol/python-sdk) — تطوير خوادم `FastMCP` القياسية وبروتوكول `stdio`.
- [FastAPI — Lifespan Events & Production Deployment](https://fastapi.tiangolo.com/advanced/events/) — بناء خدمات وكلاء غير متزامنة قابلة للاختبار والنشر.
- [OpenTelemetry — Traces Concept](https://opentelemetry.io/docs/concepts/signals/traces/) — التتبع الشجري القياسي وحقول `gen_ai.*`.
- [SQLite — Write-Ahead Logging (WAL)](https://www.sqlite.org/wal.html) — استمرارية الحالة لمخازن `HITL` ومفاتيح الإيقاف الطارئ.
- [Tenacity — Retrying Library for Python](https://tenacity.readthedocs.io/en/latest/) — سياسات إعادة المحاولة المنضبطة للأعطال العابرة.
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — إطار حوكمة الذكاء الاصطناعي ونظام حماية البيانات الشخصية (`PDPL`).
- [NIST AI Resource Center (`AIRC`) — AI Risk Management Framework](https://airc.nist.gov/) — إطار إدارة مخاطر أنظمة الذكاء الاصطناعي المؤسسية.
- [EU Artificial Intelligence Act — Official Portal](https://artificialintelligenceact.eu/) — متطلبات السجلات والإشراف البشري للأنظمة عالية المخاطر.

---

## الخطوة التالية بعد إتمام مسار الوكلاء الأذكياء

تهانينا بإتمام **مسار الوكلاء الأذكياء (`05-agentic-ai` — 28/28 وحدة)**! يمكنك الآن تحديث إنجازك في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md)، ومراجعة شهادة [`NVIDIA-Certified Professional: Agentic AI (NCP-AAI)`](../../../../CERTIFICATIONS.md)، ومواصلة التعمق عبر:
- [**المسار 01 — هندسة الذكاء الاصطناعي (`AI Engineering`)**](../../../01-ai-engineering/README.md) — بناء خدمات الذكاء الاصطناعي وخطوط الاسترجاع (`RAG`) والتقييم والنشر الإنتاجي.
- [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md) — التوسع السحابي، حاويات الإنتاج، البوابات الآلية، ومراقبة الأنظمة عالية التوفر.

[المحطة السابقة: منتج وكيل ذكي متكامل](../20-end-to-end-agent-product/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md)
