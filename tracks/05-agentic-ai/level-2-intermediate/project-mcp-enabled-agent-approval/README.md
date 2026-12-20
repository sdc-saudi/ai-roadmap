[المحطة السابقة: حالات اختبار الوكلاء](../10-agent-test-cases/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى المتقدم](../../level-3-advanced/README.md)

# مشروع المستوى المتوسط — وكيل يدعم `MCP` مع خطوة موافقة بشرية (`MCP-Enabled Agent with Approval Step`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المشروع الختامي للمستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **12 ساعة (`720` دقيقة)** (`2 س` تصميم خادم `FastMCP` وموارد `ops://` + `3 س` بناء طبقة الأمان وتثبيت `SHA-256` وكاشف التسميم + `3 س` بوابة `SQLite HITL` المرتبطة بوسوم `ToolAnnotations` + `2 س` عميل `stdio` ثنائي الوضع عبر `httpx`/`respx` + `2 س` التقييم الذهبي و`14` اختبار قبول متكامل) |
| **المتطلبات السابقة** | جميع محطات المستوى المتوسط (`06`، `07`، `07b`، `08`، `09`، `10`) |
| **الحزم الفعلية** | `mcp>=1.10`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `sqlite3` القياسية، `pytest>=8.0` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/mcp_hitl_pkg/`](starter/mcp_hitl_pkg/) · [`starter/mcp_hitl_agent.py`](starter/mcp_hitl_agent.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة** | [GitHub Copilot (GH-300)](https://learn.microsoft.com/en-us/credentials/certifications/github-copilot/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق المشروع

في عمليات السحابة وموثوقية المواقع (`SRE`) يحتاج الوكيل إلى استكشاف حالة الخدمات المصغّرة والحوادث النشطة وقراءة سياسات التشغيل عبر بروتوكول موحّد (`Model Context Protocol`)، لكن يُمنع منعاً باتاً من تنفيذ عمليات مؤثرة مثل إعادة تشغيل خدمة دفع (`restart_service`) أو تحويل حركة المرور (`drain_service_traffic`) إلا بعد مصادقة بشرية موثقة ومربوطة تشفيرياً بالمعاملات الدقيقة.

يجمع هذا المشروع الختامي كل مهارات المستوى الثاني الست في حزمة `Python` معيارية متعددة الوحدات ([`starter/mcp_hitl_pkg/`](starter/mcp_hitl_pkg/)) تتخلص نهائياً من المحاكيات الوهمية وتبني نظاماً حقيقياً عبر العمليات:

1. **خادم `FastMCP` حقيقي عبر النقل القياسي `stdio` (`mcp_server.py`):** يُطلق كعملية نظام تشغيل مستقلة (`stdio_client` + `ClientSession`) مع توجيه السجلات حصراً إلى `stderr` لمنع إفساد إطارات `JSON-RPC 2.0` على `stdout`، وبناء مخططات أدوات مسطحة (`Annotated[..., Field(...)]`)، وموارد سياسات محمية ضد اجتياز المسار (`ops://policies/...` و`ops://services/{service}/status`)، ووسوم `MCP` القياسية **`ToolAnnotations`** (`readOnlyHint=True, destructiveHint=False` للقراءة مقابل `destructiveHint=True` للعمليات التدميرية).
2. **طبقة أمان عميل `MCP` (`security.py`):** تثبيت بيان الأدوات ببصمة **`SHA-256`** ([`starter/fixtures/pinned_manifest.json`](starter/fixtures/pinned_manifest.json)) لكشف هجمات سحب البساط (`Rug-Pull`) عند تغيير وصف أداة أو مخططها أو وسم `destructiveHint`، وكاشف تسميم الأدوات (`Tool Poisoning`) لصد التعليمات الخفية ومحارف Unicode غير المرئية، وحجب البيانات الشخصية والمفاتيح بحدود hex آمنة، وتحويل مخططات `MCP` تكرارياً إلى `OpenAI strict: true` (`additionalProperties: false`، اكتمال `required`، و`0` مفاتيح `default`).
3. **بوابة موافقة بشرية دائمة فوق `SQLite` (`hitl_gate.py`):** تُفرض إلزامياً وبمبدأ الإغلاق الآمن (`Fail-Closed`) على كل أداة تحمل `ToolAnnotations.destructiveHint is True` (أو تفتقد الوسوم)، مع ربط المعاملات ببصمة `SHA-256` ضد تلاعب `TOCTOU` (`TOCTOU_ARGUMENT_MISMATCH`)، ومهلة صلاحية بساعة رتيبة (`APPROVAL_EXPIRED`)، واستهلاك أحادي الاستخدام (`APPROVAL_ALREADY_CONSUMED`)، والبقاء الكامل عبر إعادة تشغيل الخادم والعملية.
4. **وكيل ثنائي الوضع وتقييم ذهبي متكامل (`provider.py` + `agent.py` + `cli.py`):** عميل `httpx` حي عبر `resolve_api_key()` (`google.colab.userdata` ثم متغيرات البيئة) مقابل شريط `respx` VCR ([`starter/fixtures/recorded_mcp_agent_cassette.json`](starter/fixtures/recorded_mcp_agent_cassette.json)) للتقييم الحتمي لعدد `8` حالات ثنائية اللغة ([`starter/fixtures/golden_mcp_eval.jsonl`](starter/fixtures/golden_mcp_eval.jsonl)) عبر خادم `FastMCP` الحقيقي.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُنشئ طبقة خادم `MCP` عبر عمليات منفصلة وبوابة `SQLite HITL` لتطبيق داخلي صغير يمتلك واجهة REST واحدة ثابتة ولا يتيح للوكيل أي أدوات تعديل أو كتابة؛ في تلك الحالة يكفي عميل HTTP مباشر بقائمة سماح للقراءة فقط. كما لا تعتمد على `stdio` المحلي وحده في بيئة إنتاجية متعددة المستأجرين على خوادم بعيدة؛ انتقل عندها إلى نقل `Streamable HTTP` محمي برموز `OAuth 2.1` وربط `RFC 8707` كما درست في المحطة 07.

---

## المعمارية الإنتاجية للمشروع

```mermaid
flowchart LR
    OP["SRE Operator (AR/EN)"] --> PII["1. Hex-Safe PII Redactor"]
    PII --> AGENT["2. Dual-Mode MCPApprovalAgent<br/>(httpx Live API / respx VCR)"]
    AGENT -->|"stdio JSON-RPC 2.0"| SRV["3. Real FastMCP Subprocess<br/>(mcp_server.py)"]
    SRV -->|"tools/list"| SEC["4. Tool-Poisoning Scan +<br/>SHA-256 Manifest Pin"]
    SEC -- "Drift / Poisoned" --> BLOCK1["Fail-Closed Abort<br/>(RugPull / Poisoning Error)"]
    SEC -- "Verified" --> ANN{"5. ToolAnnotations<br/>destructiveHint?"}
    ANN -- "False (Read-Only)" --> EXEC1["Auto tools/call via stdio"]
    ANN -- "True / Missing" --> GATE["6. Durable SQLite HITL Gate<br/>(SHA-256 + Monotonic TTL)"]
    GATE -- "Approve & Hash Valid" --> EXEC2["Single-Use tools/call +<br/>Mark CONSUMED"]
    GATE -- "Tampered / Expired / Replay / Reject" --> BLOCK2["Blocked + SQLite Audit Log"]
```

---

## التوصية الإنتاجية الافتراضية (أواخر 2026) ومعادلة الموثوقية

| المكوّن | الخيار الافتراضي في المشروع | لماذا هو الأفضل هندسياً؟ |
| :--- | :--- | :--- |
| **بروتوكول الأدوات والموارد** | `FastMCP` القياسي عبر `stdio` مع `ToolAnnotations` القياسية ومخططات مسطحة | التزام كامل بمواصفة `MCP`، وفصل واضح بين القراءة والتدمير دون حقول غير قياسية |
| **أمان طبقة العميل** | تثبيت `SHA-256` شامل لحقول `(name, description, inputSchema, annotations)` + فحص تسميم الأدوات | يكشف التلاعب الصامت بوصف الأداة أو تحويل `destructiveHint` من `True` إلى `False` |
| **بوابة الموافقة الدائمة** | `DurableMCPApprovalGate` فوق `SQLite` مع بصمة `SHA-256` وساعة رتيبة (`Monotonic TTL`) | يمنع هجمات `TOCTOU` وإعادة التشغيل والتكرار ويحافظ على التذاكر عبر Restart |
| **النقل والاختبار الحتمي** | `httpx` + `respx` VCR مع إطلاق فعلي لخادم `FastMCP` عبر `stdio` في `pytest` | يختبر طبقة `JSON-RPC 2.0` والعملية الفرعية و`SQLite` حقيقياً في `CI` دون تكلفة LLM |

### نموذج الأمان المركّب وتقليص المخاطر في بوابة `MCP + HITL`

إذا كان احتمال استدعاء الوكيل لأداة تدميرية عن طريق الخطأ أو حقن غير مباشر هو $p_{\text{unsafe}}$، واحتمال تجاوز بوابات الكشف المستقلة (فحص التسميم $d_{\text{poison}}$، وتثبيت البيان $d_{\text{pin}}$، والمراجعة البشرية المربوطة ببصمة `SHA-256` بنسبة اكتشاف $d_{\text{hitl}}$) مستقلاً، فإن الخطر المتبقي للتنفيذ غير المصرح به يهبط أسيّاً:

$$P_{\text{breach}} = p_{\text{unsafe}} \cdot (1 - d_{\text{poison}}) \cdot (1 - d_{\text{pin}}) \cdot (1 - d_{\text{hitl}})$$

وبالمقابل، يحسب مقياس اتساق الوكيل عبر $k$ عمليات تشغيلية متتالية ($\text{pass}^k$) قدرة الحزمة على اجتياز سيناريوهات القراءة والموافقة والرفض دون تراجع:

$$\text{pass}^k_{\text{Bernoulli}} = \hat{p}^k$$

لذلك نفرض في بوابة القبول الذهبي للمشروع اجتياز **`8/8`** (`100%`) من حالات [`starter/fixtures/golden_mcp_eval.jsonl`](starter/fixtures/golden_mcp_eval.jsonl) عبر خادم `FastMCP` الحقيقي.

---

## أعطال الإنتاج الشائعة التي تعالجها الحزمة

| العطل الإنتاجي | كيف تكتشفه الحزمة وتمنعه؟ |
| :--- | :--- |
| **1. إفساد قناة `stdio` بسجلات `print()`** | `mcp_server.py` يضبط `logging.basicConfig(stream=sys.stderr)` حصراً حتى تبقى قناة `stdout` مخصصة لإطارات `JSON-RPC 2.0` |
| **2. هجوم سحب البساط (`Rug-Pull`) عبر تبديل `destructiveHint`** | `compute_tool_manifest_hash()` يضمّن حقل `annotations` داخل بصمة `SHA-256` فيُرفع `RugPullDetectedError` فوراً |
| **3. تلاعب `TOCTOU` بتغيير الخدمة من `payments-api` إلى `ledger-api`** | `verify_before_execution()` يعيد حساب `canonical_tool_action_hash()` ويحجب التنفيذ برمز `TOCTOU_ARGUMENT_MISMATCH` |
| **4. ضياع التذكرة أو تكرار التنفيذ بعد إعادة تشغيل العملية** | تخزين التذاكر في `SQLite` وتحويلها ذرياً إلى `CONSUMED` يحفظ المنع عبر إعادة التشغيل (`APPROVAL_ALREADY_CONSUMED`) |
| **5. غياب وسوم `ToolAnnotations` على أداة خارجية** | دالة `is_tool_destructive()` تطبق مبدأ الإغلاق الآمن (`Fail-Closed`) وتلزم الموافقة البشرية لأي أداة غير مصنفة صراحة كقراءة فقط |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

```bash
# 1. تشغيل العرض المتكامل عبر خادم FastMCP الحقيقي وبوابة SQLite HITL
PYTHONDONTWRITEBYTECODE=1 python3 starter/mcp_hitl_agent.py

# 2. تشغيل بوابة التقييم الذهبي لعدد 8 حالات عبر stdio
PYTHONDONTWRITEBYTECODE=1 python3 starter/mcp_hitl_agent.py --eval

# 3. تشغيل حزمة اختبارات القبول الكاملة (14 اختباراً عبر stdio حقيقي)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **خادم `FastMCP` حقيقي عبر `stdio` و`ToolAnnotations`** | 25% | إطلاق العملية الفرعية، والمخططات المسطحة، وموارد `ops://` المحمية، وتصدير `OpenAI strict: true` |
| **تثبيت `SHA-256` وكاشف تسميم الأدوات وحجب PII** | 25% | كشف `RugPullDetectedError` لتعديل الوصف والوسوم، ومنع `ToolPoisoningError` و`ResourceAccessError` وحجب hex آمن |
| **بوابة `SQLite HITL` (`TOCTOU` + `TTL` + `Replay` + `Restart`)** | 30% | إيقاف كل `destructiveHint=True`، وحجب `TOCTOU_ARGUMENT_MISMATCH` و`APPROVAL_EXPIRED` و`APPROVAL_ALREADY_CONSUMED` عبر Restart |
| **التقييم الذهبي وهندسة الحزمة (`starter/`)** | 20% | اجتياز `8/8` حالات ثنائية اللغة في `golden_mcp_eval.jsonl` وحزمة معيارية نظيفة تجتاز `ruff` و`pytest` |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [GitHub Copilot (GH-300)](https://learn.microsoft.com/en-us/credentials/certifications/github-copilot/) — الشهادة المقترحة بعد إتمام المستوى المتوسط في التطوير المعزز بالذكاء الاصطناعي وتكامل أدوات الوكلاء.
- [Model Context Protocol (MCP) — Official Specification](https://modelcontextprotocol.io/specification) — المواصفة الرسمية لبروتوكول `MCP`، والنقل عبر `stdio`، ووسوم `ToolAnnotations` والموارد.
- [Official MCP Python SDK (`FastMCP` & `ClientSession`)](https://github.com/modelcontextprotocol/python-sdk) — الحزمة الرسمية المستخدمة لبناء الخادم والعميل عبر العمليات في المشروع.
- [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — ضوابط الحماية ضد حقن الأوامر غير المباشر والصلاحية المفرطة (`Excessive Agency`).
- [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — عقود استدعاء الأدوات الصارمة (`strict: true`) وربط مخرجات الأدوات.
- [Python `sqlite3` Durable State Documentation](https://docs.python.org/3/library/sqlite3.html) — التخزين الدائم لتذاكر الموافقة وسجل التدقيق عبر إعادة التشغيل.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — تشغيل أشرطة `HTTP` متعددة الجولات حتمياً في `CI`.

---

## قائمة تسليم المشروع لمعرض الأعمال (`Portfolio`)

- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py` واجتياز جميع الاختبارات (`14/14`) بنسبة `100%`.
- [ ] تشغيل `PYTHONDONTWRITEBYTECODE=1 python3 starter/mcp_hitl_agent.py --eval` والتأكد من `gate_passed=true` (`8/8`).
- [ ] إضافة أداة تشغيلية ثالثة مع وسم `ToolAnnotations` وتحديث `pinned_manifest.json` داخل مستودع GitHub خاص.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[المحطة السابقة: حالات اختبار الوكلاء](../10-agent-test-cases/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المستوى المتقدم](../../level-3-advanced/README.md)
