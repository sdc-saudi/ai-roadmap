[المحطة السابقة: وكلاء البرمجة واستخدام الحاسوب](../19b-coding-and-computer-use-agents/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-governed-production-agent-audit-logs/README.md)

# المحطة 20 — بناء منتج وكيل ذكي متكامل (`End-to-End Agent Product`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/20-end-to-end-agent-product/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الصيغة التعليمية** | دفتر تفاعلي + خدمة `FastAPI` و`FastMCP` متكاملة (`Colab Notebook` على `CPU`) |
| **الوقت الواقعي** | **180 دقيقة** (`30 د` تصميم المعمارية الموحدة للمنتج + `55 د` ربط `FastAPI` بخادم `FastMCP` حقيقي عبر `stdio` + `55 د` دمج `SQLite HITL` وحاكم `tiktoken` وتتبع `OpenTelemetry` وسجل `HMAC-SHA256` + `40 د` واجب إثبات البناء وبوابة `12` اختباراً) |
| **المتطلبات السابقة** | [وكلاء البرمجة واستخدام الحاسوب (`19b`)](../19b-coding-and-computer-use-agents/README.md) · [الحوكمة وسجلات التدقيق (`19`)](../19-governance-and-audit-trails/README.md) · [المراقبة والتعامل مع الحوادث (`18`)](../18-observability-and-incident-handling/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `mcp>=1.12` (`FastMCP` و`ClientSession` و`stdio_client`)، `opentelemetry-sdk>=1.28`، `pydantic>=2.9`، `tiktoken>=0.7`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) · [`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) · [`examples/fixtures/recorded_e2e_agent_cassette.json`](examples/fixtures/recorded_e2e_agent_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_e2e_product_checkpoint.py`](tests/test_e2e_product_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كثيراً ما ينجح المهندس في بناء كل طبقة على حدة (أداة `MCP` مستقلة، أو قاطع ميزانية معزول، أو سجل تدقيق منفرد)، ثم ينهار النظام عند دمجها في **منتج خدمة وكيل حقيقي (`Production Agent Product`)**: يتسرّب سطر طباعة إلى `stdout` فيُفسد بروتوكول `MCP stdio`، أو يُعاد تشغيل الخادم فتضيع تذاكر الموافقة البشرية `HITL` المخزنة في الذاكرة، أو تُسجّل بيانات العملاء الشخصية داخل خصائص `OpenTelemetry` قبل التنقيح، أو تتضخم فاتورة رموز الاستدلال دون قاطع دائرة.

يبني [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) و[`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) **خدمة عمليات ثنائية اللغة متكاملة فوق `FastAPI` و`FastMCP`** تربط جميع ركائز المسار الست في خط تشغيل إنتاجي واحد قابل للاختبار الحتمي:

1. **خادم أدوات `FastMCP` حقيقي عبر عملية `stdio` فرعية (`examples/mcp_ops_server.py`):** يعرّف معاملات مسطّحة عبر `Annotated[..., Field(...)]`، ووسوم `ToolAnnotations` تفرّق بوضوح بين القراءة (`get_order_status` مع `readOnlyHint=True`) والعمليات المالية الحساسة (`issue_customer_refund` مع `destructiveHint=True`)، مع مورد السياسة `ops://policies/refunds` وسجلات `stderr` حصرية.
2. **مخطّط ثنائي الوضع (`DualModeProductPlanner`):** يرسل مخطط `OpenAI strict: true` التكراري عبر `httpx` (سواء نحو واجهة OpenAI الحية عبر `resolve_api_key` وأسرار Colab أو عبر شريط `respx VCR` الحتمي).
3. **بوابة موافقة بشرية دائمة فوق `SQLite WAL` (`SQLiteHITLApprovalStore`):** تُعلّق تلقائياً أي أداة تحمل `destructiveHint=True` وتقيّد معاملاتها ببصمة `SHA-256` معيارية تمنع التلاعب بين وقت الموافقة والتنفيذ (`TOCTOU`) وتضبط مهلة الانتهاء بساعة رتيبة قابلة للحقن.
4. **حاكم تكلفة وكمون عبر `tiktoken` (`TokenCostBudgetGovernor`):** يحتسب الرموز المخبّأة (`cached_tokens`) ورموز الاستدلال (`reasoning_tokens`) عبر ترميز `o200k_base` ويفتح قاطع الدائرة (`BUDGET_CIRCUIT_OPEN` أو `LATENCY_SLA_EXCEEDED`) فور تجاوز السقف.
5. **تتبع شجري عبر `opentelemetry-sdk` وسجل تدقيق `HMAC-SHA256`:** يُصدر نطاقات أب-ابن (`agent.run -> gen_ai.plan -> mcp.tool_call`) مع معالج حجب مسبق آمن للست عشري وفق `SDAIA / PDPL`، ويوثق كل قرار في ملف `.jsonl` موقّع بسلسلة `SHA-256` + `HMAC-SHA256` وثلاثية المساءلة (`acting_human_id -> delegating_agent_id -> tool_name`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة المنتج | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **واجهة الخدمة والأدوات** | `FastAPI` (`lifespan`) + خادم `FastMCP` قياسي (`stdio` محلياً أو `Streamable HTTP` عبر الشبكة) بوسوم `ToolAnnotations` | استدعاءات `gRPC` داخلية عالية الكثافة للخدمات التي لا تحتاج منظومة عملاء `MCP` | محاكاة `MCP` بقاموس دوال داخل الذاكرة أو كتابة السجلات إلى `stdout` |
| **حالة الموافقات (`HITL`)** | تخزين دائم في `SQLite WAL` (للنسخة المفردة) أو `PostgreSQL` (متعددة النسخ) مع ربط `SHA-256` ومهلة `TTL` | ربط الموافقات بمحرك سير عمل مستديم (`Temporal` / `LangGraph Checkpointer`) للمهام الممتدة لأيام | حفظ تذاكر الموافقة في قاموس `dict` داخل الذاكرة فيضيع عند إعادة التشغيل |
| **ضبط التكلفة والمراقبة** | عدّاد `tiktoken` لرموز التخزين المؤقت والاستدلال + `opentelemetry-sdk` (`gen_ai.*`) مع تنقيح مسبق آمن للست عشري | التصدير إلى مجمع `OTel Collector` خارجي (`Langfuse` / `Arize Phoenix`) مع تصفية مزدوجة | تصدير نص الطلب الخام إلى التتبع أو تجاهل تكلفة رموز الاستدلال |
| **سجل التدقيق والمساءلة** | ملف `.jsonl` إلحاقي موقّع بخوارزمية `HMAC-SHA256` وثلاثية `acting_human_id -> delegating_agent_id -> tool_name` | إرسال القيود الموقّعة إلى مخزن `WORM` مركزي مع تدوير دوري لمعرّف `key_id` | الاكتفاء بسجل نصي عادي قابل للتعديل دون توقيع تشفيري أو نسبة بشرية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُغلّف استعلاماً بسيطاً للقراءة فقط داخل خدمة `FastAPI` كاملة مع عملية `FastMCP` فرعية ومخزن `SQLite HITL` وسجل `HMAC-SHA256` إذا لم تكن هناك أدوات تعديلية أو التزامات تدقيق رقابية؛ عندها يكفي مسار خفيف بمخرج منظم (`Structured Outputs`) وتتبع أساسي. يُبرَّر هذا التكامل الكامل حين يجمع المنتج بين أدوات قراءة وتنفيذ مالي وموافقات بشرية وامتثال رقابي صارم.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    API["FastAPI /v1/agent/run<br/>(lifespan + /health)"] --> OTEL["OpenTelemetry Root Span<br/>(gen_ai.* + Hex-Safe PII Redaction)"]
    OTEL --> PLAN["1. Dual-Mode LLM Planner<br/>(OpenAI strict: true · httpx/respx)"]
    PLAN --> BUD{"2. tiktoken Budget<br/>& Latency Gate"}
    BUD -- "Exceeded" --> BLK["BUDGET_CIRCUIT_OPEN"]
    BUD -- "OK" --> ANN{"3. FastMCP ToolAnnotations<br/>destructiveHint?"}
    ANN -- "False (Read-Only)" --> MCP1["4a. FastMCP stdio Call<br/>get_order_status"]
    ANN -- "True (Destructive)" --> HITL["4b. SQLite WAL HITL Gate<br/>(SHA-256 TOCTOU + Clock TTL)"]
    HITL -- "POST /v1/approvals/{id}/decision" --> MCP2["5. FastMCP stdio Call<br/>issue_customer_refund"]
    MCP1 & MCP2 & BLK --> AUD["6. HMAC-SHA256 JSONL Ledger<br/>(Human -> Agent -> Tool)"]
```

### معادلات تكلفة الجلسة وقيد السلامة المجمّع للمنتج (`Product Cost & Safety Equations`)

1. **معادلة التكلفة الدقيقة مع الرموز المخبّأة ورموز الاستدلال (`Token-Tiered Cost Equation`):**
   بفصل رموز الإدخال المخبّأة $T_{\text{cached}}$ عن غير المخبّأة $(T_{\text{in}} - T_{\text{cached}})$ وفصل رموز الاستدلال $T_{\text{reason}}$ عن المخرجات القياسية $(T_{\text{out}} - T_{\text{reason}})$، تُحسب تكلفة الجولة الواحدة كما يلي:

$$C_{\text{turn}} = \frac{(T_{\text{in}} - T_{\text{cached}}) r_{\text{in}} + T_{\text{cached}} r_{\text{cached}} + (T_{\text{out}} - T_{\text{reason}}) r_{\text{out}} + T_{\text{reason}} r_{\text{reason}}}{10^6}$$

2. **شرط السماح بتنفيذ أداة `MCP` تعديلية (`Destructive Tool Execution Invariant`):**
   لا يُستدعى خادم `FastMCP` لأي أداة تحمل `destructiveHint=True` إلا عند تطابق بصمة المعاملات المعتمدة مع المعاملات الفعلية داخل مهلة الساعة الرتيبة:

$$\text{ExecuteDestructive}(\tau, \mathbf{a}, \text{id}) \iff \bigl(\text{Status}(\text{id}) = \texttt{APPROVED}\bigr) \;\land\; \bigl(t_{\text{now}} \le t_{\text{exp}}(\text{id})\bigr) \;\land\; \bigl(\text{SHA256}(\tau, \mathbf{a}) = h_{\text{bound}}(\text{id})\bigr)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | العرض الظاهر في الإنتاج | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار اتصال `FastMCP stdio`** | فشل فك `JSON-RPC` عند بدء تشغيل `FastAPI lifespan` | طباعة سجلات تشخيصية أو رسائل `print()` إلى `stdout` داخل خادم `MCP` | توجيه `logging.basicConfig(stream=sys.stderr)` حصراً ومنع أي كتابة حرة على `stdout` |
| **2. تنفيذ مبلغ استرداد مختلف عن المعتمد** | اعتماد `450` ريالاً ثم تنفيذ `9999` ريالاً عند الاستئناف | غياب ربط تشفيري بين تذكرة الموافقة ومعاملات الأداة الفعلية (`TOCTOU`) | حساب `canonical_args_digest` عبر `SHA-256` ومقارنته عبر `hmac.compare_digest` قبل الاستدعاء |
| **3. فقدان تذاكر `HITL` بعد إعادة التشغيل** | عودة `404` لقرارات المراجعين بعد نشر نسخة جديدة | تخزين التذاكر في ذاكرة العملية (`dict`) بدلاً من قاعدة بيانات دائمة | نقل جدول الموافقات إلى `SQLite WAL` (أو `PostgreSQL`) مع اختبار إعادة فتح قاعدة البيانات |
| **4. تسرب بيانات العملاء في `OpenTelemetry`** | ظهور الهوية الوطنية أو مفتاح `sk-proj-*` في لوحة التتبع | إرسال خصائص النطاقات دون معالج تنقيح مسبق آمن للست عشري | إضافة `PIIRedactingSpanProcessor` قبل `SimpleSpanProcessor` بحدود `(?<![A-Za-z0-9_])` |
| **5. فاتورة غير متوقعة من رموز الاستدلال** | تجاوز الميزانية اليومية رغم صغر طول النص الظاهر | احتساب رموز النص الظاهر فقط وإغفال `reasoning_tokens` | تفعيل `TokenCostBudgetGovernor` فوق `tiktoken` وفتح قاطع `BUDGET_CIRCUIT_OPEN` فور التجاوز |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) و[`notebook.ipynb`](notebook.ipynb) كامل خدمة `FastAPI` عبر `httpx.ASGITransport` مقترنةً بخادم `FastMCP` حي عبر `stdio`: استعلام عربي قرائي لطلب `ORD-9001`، ثم طلب استرداد تعديلي يُعلّق في `SQLite WAL` ويُعتمد عبر `/v1/approvals/{id}/decision`، مع التحقق من نطاقات `OpenTelemetry` المنقّحة وسلامة سجل التدقيق `HMAC-SHA256`.

```bash
# تشغيل العرض المتكامل لخدمة FastAPI + FastMCP stdio + SQLite HITL + OTel + HMAC Audit
PYTHONDONTWRITEBYTECODE=1 python3 examples/end_to_end_agent_product.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً حتمياً عبر ASGI وFastMCP stdio)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_e2e_product_checkpoint.py
```

### توزيع الوقت المقترح (180 دقيقة)

1. **معمارية المنتج الموحدة (30 دقيقة):** مراجعة تدفق الطلب عبر الطبقات الست وعقود `FastAPI` و`FastMCP`.
2. **تشغيل خادم `FastMCP` عبر `stdio` واختبارات `ASGI` (55 دقيقة):** فحص [`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) و[`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) والتحقق من `ToolAnnotations` والموارد.
3. **تدقيق `SQLite HITL` و`tiktoken` و`OTel` و`HMAC-SHA256` (55 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) والتحقق من صد `TOCTOU` وانتهاء `TTL` وفتح قاطع الميزانية.
4. **واجب إثبات البناء (40 دقيقة):** إتمام تحدي `# TODO` ومهام [`assignment.md`](assignment.md) واجتياز `12/12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المبادئ المرجعية لتصميم منتجات الوكلاء الموثوقة والقابلة للصيانة.
- [Model Context Protocol — Specification](https://modelcontextprotocol.io/specification) — المواصفة القياسية لبروتوكول الأدوات والموارد والوسوم التوضيحية (`ToolAnnotations`).
- [Official MCP Python SDK (`modelcontextprotocol/python-sdk`)](https://github.com/modelcontextprotocol/python-sdk) — مكتبة `FastMCP` و`ClientSession` والنقل القياسي `stdio`.
- [FastAPI — Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) — إدارة بدء التشغيل والإغلاق الآمن لاتصالات الوكيل والمخازن الدائمة.
- [FastAPI — Async Tests with `httpx.ASGITransport`](https://fastapi.tiangolo.com/advanced/async-tests/) — اختبار خدمات الوكلاء غير المتزامنة حتمياً دون خادم شبكة خارجي.
- [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) — المعيار الموحّد لتتبع عمليات النماذج والأدوات في الإنتاج.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — دمج `MCP` والوكلاء في منتج عملي قابل للاختبار.
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — بناء خوادم `MCP` بلغة `Python` وربطها بالخدمات الإنتاجية.

[المحطة السابقة: وكلاء البرمجة واستخدام الحاسوب](../19b-coding-and-computer-use-agents/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-governed-production-agent-audit-logs/README.md)
