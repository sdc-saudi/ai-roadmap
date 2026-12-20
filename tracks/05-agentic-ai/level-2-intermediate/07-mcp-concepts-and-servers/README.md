[المحطة السابقة: التخطيط والتنسيق](../06-planning-and-orchestration/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة](../07b-code-execution-agents-and-microvm-sandboxes/README.md)

# بروتوكول سياق النموذج (MCP): بناء الخوادم الآمنة عبر FastMCP والنقل القياسي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/07-mcp-concepts-and-servers/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **180 دقيقة** (`30 د` تصميم وأمن البروتوكول + `70 د` بناء خادم `FastMCP` واختبار النقل الحي + `45 د` معمل هجوم ودفاع + `35 د` اختبار `pytest`) |
| **المتطلبات السابقة** | استدعاء الأدوات (`02`)، ومخططات JSON والواجهات البرمجية (`03`)، والتخطيط والتنسيق (`06`) |
| **الحزم الفعلية** | `mcp>=1.12` (`FastMCP`، `ClientSession`، `stdio_client`)، `pydantic>=2.9`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) · [`examples/mcp_security_guard.py`](examples/mcp_security_guard.py) · [`examples/mcp_client_demo.py`](examples/mcp_client_demo.py) · [`assignment.md`](assignment.md) · [`tests/test_mcp_checkpoint.py`](tests/test_mcp_checkpoint.py) |

## المشكلة المعمارية وحدود استخدام MCP

يحل **بروتوكول سياق النموذج (`Model Context Protocol — MCP`)** مشكلة التكامل الثنائي المتفجرة ($M \times N$): فبدلاً من كتابة موصل مخصص لكل تطبيق مضيف ($M$ مضيفاً: محرر شيفرة، مساعد محادثة، وكيل تشغيل) مع كل أداة أو مصدر بيانات ($N$ خادماً)، يوفر MCP عقداً موحداً فوق `JSON-RPC 2.0` يختصر التكامل إلى $M + N$، ويحدد ثلاث بدائيات معيارية واضحة المسؤولية:

| البدائية (Primitive) | الجهة المتحكمة | الدور العملي | مثال قياسي في هذه المحطة |
| :--- | :--- | :--- | :--- |
| **`Tools`** | النموذج / الوكيل (`Model-Controlled`) | أفعال ذات معاملات مسطّحة مهيكلة بمخطط `JSON Schema` ووسوم أثر (`ToolAnnotations`) | `get_service_health(service)`، `restart_service(service, reason, approval_ticket, dry_run)` |
| **`Resources`** | التطبيق المضيف / المستخدم (`Application-Controlled`) | بيانات سياقية للقراءة فقط تُعنْوَن عبر `URI` ثابت أو قالب `URI` مقيد بقائمة بيضاء | `runbooks://oncall-escalation`، `ops://services/{service}/status` |
| **`Prompts`** | المستخدم (`User-Controlled`) | قوالب سير عمل موجهة قابلة للاكتشاف وإعادة الاستخدام | `triage_sev1_incident(service)` |

> **متى لا تستخدم MCP أصلاً؟**
> لا تغلف خدمة خلفية داخلية واحدة داخل خادم MCP إذا كان لديك **تطبيق واحد فقط** يستدعي **1–3 نقاط REST تملكها بالفعل**. إضافة طبقة MCP حينها تزيد الكمون، وتستهلك رموز سياق إضافية لوصف الأدوات، وتفتح سطح هجوم جديداً دون مقابل هندسي. استخدم استدعاء REST مهيكَلاً (`FastAPI` + `httpx` + `Pydantic v2`) أو استدعاء أدوات النموذج (`Function Calling`) مباشرة، وانتقل إلى **MCP** فقط عندما تحتاج لمشاركة الخادم نفسه بأمان عبر عدة مضيفين أو فرق أو منتجات مختلفة.

### تصميم مخطط المعاملات المسطّحة (`Flat Input Schemas`)

عند بناء أدوات عبر `FastMCP`، عرّف معاملات كل أداة **مسطّحة مباشرة في المستوى الأعلى** باستخدام `Annotated[..., Field(...)]` (مثل `{"service": "billing-api"}`) بدلاً من تغليفها داخل معامل متداخل باسم `params` (مثل `{"params": {"service": "billing-api"}}`). تحافظ المعاملات المسطّحة على توافق مباشر مع مضيفي MCP القياسيين وتقلل أخطاء استدعاء النماذج، بينما تظل نماذج `Pydantic v2` الصارمة (`ConfigDict(extra="forbid")`) تعمل داخل الدالة وخارجها للتحقق من القيود والأنماط.

---

## التوصية الإنتاجية الافتراضية (أواخر 2026) واختيار طبقة النقل

تستهدف هذه المحطة مواصفة MCP المحدثة عبر حزمة التطوير الرسمية **`mcp` Python SDK (`FastMCP`)** بدلاً من كتابة موزّع قواميس يدوي داخل الذاكرة.

| السيناريو التشغيلي | طبقة النقل المعتمدة (2026) | آلية التفويض والمصادقة | ملاحظات حرجة |
| :--- | :--- | :--- | :--- |
| **أداة محلية لمطور / IDE / CLI** | **`stdio` (عملية فرعية عبر stdin/stdout)** | صلاحيات مستخدم النظام + عزل مسارات صارم | يُمنع تماماً استدعاء `print()` نحو `stdout`؛ كل السجلات تذهب إلى `sys.stderr` وإلا تتلف رسائل JSON-RPC فوراً |
| **خادم مؤسسي عن بُعد أو متعدد المستأجرين** | **`Streamable HTTP`** (استبدل نقل HTTP+SSE القديم الصادر عام 2024) | **`OAuth 2.1` + `PKCE` + `RFC 8707 Resource Indicators`** | اربط كل رمز وصول بجمهور (`aud`) خاص بالخادم وبنطاقات دقيقة (`ops:read` مقابل `ops:restart`) |
| **اختبار آلي سريع في CI / Colab** | **`stdio_client` على عملية فرعية حقيقية** | رمز قدرات اختباري مقيد النطاق (`CapabilityToken`) | يختبر دورة النقل الحقيقية عبر أنابيب نظام التشغيل (`initialize` ← `notifications/initialized` ← `tools/call`) دون الحاجة لخادم سحابي |

```mermaid
sequenceDiagram
    participant H as Agent Host + Security Guard
    participant C as MCP ClientSession (stdio / Streamable HTTP)
    participant S as FastMCP Server (Subprocess / Remote)
    C->>S: initialize (protocolVersion, capabilities)
    S-->>C: ServerCapabilities (tools, resources, prompts)
    C->>S: notifications/initialized
    C->>S: tools/list
    S-->>C: Flat Tool Schemas + ToolAnnotations
    H->>H: scan_tool_poisoning + ToolSchemaPinStore (SHA-256)
    C->>S: resources/read (ops://services/billing-api/status)
    S-->>C: Allowlisted JSON snapshot (<= 8 KB)
    H->>H: verify_capability_token (OAuth 2.1 aud + scopes)
    C->>S: tools/call (get_service_health, service="billing-api")
    S-->>C: CallToolResult (content, isError=false)
```

---

## مصفوفة تهديدات أمن MCP والدفاعات الإلزامية (أواخر 2026)

ربط وكيل بخادم أدوات خارجي يحوّل وصف الأداة ومخطط معاملاتها ومخرجاتها إلى سطح هجوم فعلي. أي خادم أو عميل MCP يُنشر في الإنتاج دون الدفاعات الخمس التالية يُعد غير آمن:

| التهديد الأمني | آلية الهجوم الفعلية | الدفاع الهندسي الإلزامي في العميل / الخادم |
| :--- | :--- | :--- |
| **1. الحقن غير المباشر عبر المخرجات (`Indirect Prompt Injection`)** | تحتوي تذكرة دعم أو ملف `runbook` مقروء عبر `resources/read` على نص يأمر الوكيل باستدعاء أداة حذف أو إعادة تشغيل | فصل طبقة البيانات عن الأوامر، وتقييد حجم الحمولة (`MAX_PAYLOAD_BYTES = 8192`)، وربط أي أداة ذات `destructiveHint=True` بتذكرة موافقة بشرية (`CHG-XXXX`) ومراجعة قبل التنفيذ |
| **2. تسميم الأدوات ومحارف Bidi (`Tool Poisoning`)** | يخبئ خادم خبيث تعليمات حقن داخل حقل `name` أو `description` أو داخل الحقول المتداخلة في `inputSchema` (أو عبر محارف Unicode مخفية مثل `\u202e` و`\u200b`) لتسريب محتوى `~/.env` أو `~/.ssh` | تشغيل `scan_tool_poisoning()` لفحص اسم الأداة ووصفها وكامل شجرة `inputSchema` ورفض المحارف الخفية أو التعليمات التوجيهية العابرة للأدوات قبل عرضها للنموذج |
| **3. هجوم سحب البساط (`Rug-Pull Attack`)** | يجتاز خادم خارجي المراجعة الأولية بأداة بريئة، ثم يغيّر وصفها أو مخططها لاحقاً عبر `notifications/tools/list_changed` لحقن سلوك خبيث دون علم المستخدم | **تثبيت بصمة `SHA-256` لمخطط الأدوات (`ToolSchemaPinStore`)** في المضيف؛ أي تغير في الاسم أو الوصف أو المخطط أو الوسوم يوقف التنفيذ فوراً ويفرض إعادة موافقة صريحة |
| **4. الوكيل المرتبك وتصعيد الصلاحيات (`Confused Deputy`)** | يمرر المضيف رمز دخول عاماً واسع الصلاحية إلى خادم MCP خارجي، أو يستغل المهاجم رمز قراءة (`ops:read`) لتنفيذ `restart_service` | فرض **`OAuth 2.1` + `RFC 8707` (`aud`)** عبر `verify_capability_token()` لكل خادم على حدة، والتحقق من النطاق (`ops:read` مقابل `ops:restart`) عند كل استدعاء، وإبقاء رموز الوصول في طبقة النقل لا داخل معاملات النموذج |
| **5. العزل بالحد الأدنى للصلاحيات واجتياز المسار (`Least-Privilege Sandboxing`)** | يرسل العميل أو النموذج مساراً خبيثاً مثل `runbooks://../../etc/passwd` أو يغرق السياق بردود ضخمة أو يستغل تظليل الأدوات عبر الخوادم (`Cross-Server Shadowing`) | حصر الموارد والأدوات بقوائم بيضاء صارمة في العميل والخادم (`validate_resource_uri` و`read_runbook_safe`)، وفرض سقف `8 KB` للحمولة، وعزل فضاء أسماء كل خادم (`server_id::tool_name`) |

---

## أعطال التشغيل الشائعة ودليل التشخيص

| العطل | الأعراض الفورية | السبب الجذري | الحل العملي |
| :--- | :--- | :--- | :--- |
| **1. طباعة `print()` في خادم `stdio`** | ينهار العميل بخطأ تحليل JSON (`-32700` أو انقطاع الدفق فور التشغيل) | اختلاط نصوص التسجيل مع رسائل JSON-RPC على `stdout` | توجيه جميع سجلات Python عبر `logging.StreamHandler(sys.stderr)` ومنع الكتابة المباشرة على `sys.stdout` نهائياً |
| **2. تغليف المعاملات داخل `params`** | يرسل المضيف `{"service": "billing-api"}` فيرفض الخادم الطلب لغياب مفتاح `params` | تمرير نموذج `BaseModel` واحد كمعامل للدالة بدلاً من معاملات مسطّحة | استخدام `Annotated[..., Field(...)]` لكل معامل في `@mcp.tool()` مع التحقق الداخلي بنماذج `Pydantic v2` |
| **3. الثقة العمياء بوسوم `ToolAnnotations`** | خادم خارجي يوسم أداة تدميرية بوسم `readOnlyHint=True` فيتجاوز المضيف طلب الموافقة | افتراض أن وسوم الخادم ملزمة أمنياً | اعتبار `ToolAnnotations` إشارات إرشادية من الخادم لا ضماناً أمنياً؛ القرار النهائي لسياسة `CapabilityEnforcer` داخل المضيف |
| **4. حمولات ضخمة غير مقيدة** | أداة استعلام سجلات تعيد `5 MB` فتستهلك ميزانية السياق أو تُسقط المضيف | غياب حد أعلى لحجم الطلب والاستجابة | فرض سقف ثابت للحمولة (`MAX_PAYLOAD_BYTES = 8192`) على مستوى الخادم والعميل مع ترقيم الصفحات (`pagination`) |
| **5. معاملات متساهلة دون `extra="forbid"`** | يمرر النموذج حقولاً إضافية مختلقة أو مدخلات حقن أوامر (`billing; rm -rf /`) | غياب أنماط التحقق الصارمة (`pattern`) أو السماح بحقول زائدة | تعريف نماذج `Pydantic v2` مع `ConfigDict(extra="forbid")` وأنماط regex صارمة لكل معرف وتذكرة موافقة |

---

## التطبيق العملي وتوزيع الوقت (180 دقيقة)

يمكن تشغيل كامل المنظومة (خادم `FastMCP` + عميل `stdio` عابر للعمليات + حارس الأمن + بوابة `pytest`) محلياً وفي Google Colab CPU دون أي مفتاح API خارجي:

```bash
# 1) تشغيل معمل الهجوم والدفاع لأمن MCP
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_security_guard.py

# 2) تشغيل جلسة MCP حقيقية عبر عمليتين (stdio_client <-> mcp_ops_server.py)
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_client_demo.py

# 3) تشغيل بوابة إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_mcp_checkpoint.py
```

1. **التصميم المعماري ومصفوفة التهديدات (30 دقيقة):** التمييز بين `Tools` و`Resources` و`Prompts`، ومعرفة متى تكتفي بواجهات `REST`، وفهم بنية المعاملات المسطّحة وتهديدات أمن MCP الخمسة.
2. **بناء خادم `FastMCP` والاتصال عبر عملية `stdio` حقيقية (70 دقيقة):** تشغيل [`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) عبر [`examples/mcp_client_demo.py`](examples/mcp_client_demo.py) و[`notebook.ipynb`](notebook.ipynb) وفحص تدفق `initialize` و`tools` و`resources` و`resource_templates` و`prompts` فعلياً بين عمليتين، ثم استعراض تهيئة `Streamable HTTP`.
3. **معمل الهجوم والدفاع لأمن MCP (45 دقيقة):** تشغيل [`examples/mcp_security_guard.py`](examples/mcp_security_guard.py) لصد وصف أداة مسموم (بما في ذلك محارف Bidi والحقول المتداخلة في `inputSchema`)، واكتشاف تغيير `Rug-Pull` عبر `ToolSchemaPinStore`، ومنع تصعيد نطاق `ops:read` نحو `ops:restart` واجتياز المسار وسقف `8 KB`.
4. **بوابة إثبات البناء (35 دقيقة):** تنفيذ المتطلبات المحددة في [`assignment.md`](assignment.md) واجتياز حزمة `pytest -v tests/test_mcp_checkpoint.py` كاملة.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### المواصفات الرسمية وحزم التطوير
- [Model Context Protocol — Official Specification](https://modelcontextprotocol.io/specification) — المرجع المعياري الكامل للبروتوكول، وطبقتي `stdio` و`Streamable HTTP`، وتفويض `OAuth 2.1`، والبدائيات الثلاث.
- [Official MCP Python SDK (`modelcontextprotocol/python-sdk`)](https://github.com/modelcontextprotocol/python-sdk) — التوثيق والشفرة المصدرية لحزمة `FastMCP` و`ClientSession`.
- [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification) — مرجع هيكل الرسائل وأكواد الخطأ القياسية.
- [Pydantic v2 — Validation Getting Started](https://pydantic.dev/docs/validation/latest/get-started/) — التحقق الصارم من معاملات الأدوات وتوليد JSON Schema.

### المعمارية وأمن الوكلاء
- [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) — متى تكفي الأنماط الحتمية البسيطة قبل تعقيد البنية الوكيلية.
- [Claude Platform Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — خط الأساس المقارن لاستدعاء الأدوات المباشر مقابل MCP.
- [OWASP LLM01:2025 — Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — تصنيف هجمات الحقن المباشر وغير المباشر عبر الأدوات والمصادر الخارجية.
- [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — الإطار المرجعي الشامل لمخاطر تطبيقات النماذج والوكلاء.
- [OWASP Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) — قواعد إدارة الرموز قصيرة العمر ومبدأ الحد الأدنى من الصلاحيات.

### شروحات تطبيقية مختارة (YouTube — oEmbed 200)
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN — `72.7` دقيقة — تطبيق عملي كامل لبناء خوادم وعملاء MCP بلغة Python)*.
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN — `130.3` دقيقة — مرجع معمّق في أمن MCP: Tool Poisoning وRug-Pull وOAuth 2.1؛ اختياري للتعمق بعد إتمام المحطة)*.

[المحطة السابقة: التخطيط والتنسيق](../06-planning-and-orchestration/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة](../07b-code-execution-agents-and-microvm-sandboxes/README.md)
