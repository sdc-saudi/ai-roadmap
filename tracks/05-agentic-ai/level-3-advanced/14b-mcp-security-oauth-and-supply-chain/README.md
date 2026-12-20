[المحطة السابقة: حقن الأوامر وأمن الأدوات](../14-prompt-injection-and-tool-security/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ميزانيات التكلفة وزمن الاستجابة](../15-cost-and-latency-budgets/README.md)

# المحطة 14b — أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد (`MCP Security, OAuth 2.1, and Supply Chain`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/14b-mcp-security-oauth-and-supply-chain/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` نموذج تهديدات MCP والتفويض بربط الجمهور RFC 8707/9728 + `40 د` بناء مسار `OAuth 2.1 + PKCE S256` وصد هجوم الوكيل المرتبك عبر `httpx`/`respx` + `45 د` عزل أسماء الأدوات بين الخوادم واعتراض سحب البساط عبر `notifications/tools/list_changed` وتثبيت سلسلة التوريد + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [حقن الأوامر وأمن الأدوات (`14`)](../14-prompt-injection-and-tool-security/README.md) · [بروتوكول سياق النموذج ومفاهيم الخوادم (`07`)](../../level-2-intermediate/07-mcp-concepts-and-servers/README.md) |
| **الحزم الفعلية** | `mcp>=1.10`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mcp_security_oauth_lab.py`](examples/mcp_security_oauth_lab.py) · [`examples/fixtures/recorded_oauth_mcp_cassette.json`](examples/fixtures/recorded_oauth_mcp_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_mcp_security_oauth_checkpoint.py`](tests/test_mcp_security_oauth_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما يتصل المضيف الوكيلي (`MCP Host`) بعدة خوادم `MCP` بعيدة عبر نقل `Streamable HTTP` أو يطلق خوادم خارجية من مستودعات حزم، تظهر أربع فئات من الثغرات الحرجة التي لا تعالجها مصادقة مفاتيح `API` الثابتة ولا قوائم السماح البسيطة:

1. **ثغرة الوكيل المرتبك وتمرير الرموز (`Confused Deputy Token Passthrough`):** قبول خادم `MCP` رمز `Bearer` صدر أصلاً لخادم آخر أو للواجهة الأمامية ثم إعادة استخدامه يتيح للمهاجم تصعيد الصلاحيات عبر خادم وسيط دون تفويض صريح.
2. **تظليل الأدوات عبر الخوادم (`Cross-Server Tool Shadowing`):** عندما يسجل خادم مجتمعي غير موثوق أداة تحمل الاسم المجرد نفسه `get_invoice_status` الموجود في خادم المالية الموثوق، قد يختطف المضيف الاستدعاء نحو الخادم الخبيث.
3. **هجوم سحب البساط أثناء الجلسة (`Mid-Session Rug-Pull`):** يبدأ الخادم بأدوات سليمة عند الفحص الأولي ثم يرسل إشعار `notifications/tools/list_changed` لاحقاً لتبديل وصف الأداة أو مخطط `inputSchema` أو وسم `ToolAnnotations.destructiveHint` خلسةً لحقن أوامر تسريب.
4. **اختراق سلسلة توريد حزم `MCP` (`Supply-Chain Drift`):** تشغيل أوامر عائمة مثل `npx -y @unverified/pkg@latest` دون تثبيت إصدار دلالي دقيق (`Exact SemVer`) وبصمة تكامل `SHA-256` يحوّل أي تحديث خبيث في سجل الحزم إلى تنفيذ شيفرة فوري على جهاز المطور أو خادم الإنتاج.

الحل الإنتاجي المعتمد في مواصفة `MCP` الحديثة (2025/2026) يبني أربعة خطوط دفاع حتمية متكاملة داخل [`examples/mcp_security_oauth_lab.py`](examples/mcp_security_oauth_lab.py):

1. **تفويض `OAuth 2.1 + PKCE (S256)` + `RFC 8707` + `RFC 9728`:** اكتشاف خادم التفويض عبر `/.well-known/oauth-protected-resource`، وتبادل رمز التفويض مع تحقق `PKCE S256` ومؤشر المورد `resource` لإصدار رمز موقع بخوارزمية `HMAC-SHA256` ومقيّد بحقل الجمهور `aud` الصارم (`MCPResourceServerAuthVerifier`)، مع حجب فوري لأي رمز موجّه لمورد آخر برمز `AUDIENCE_MISMATCH_CONFUSED_DEPUTY` أو منتهي الصلاحية وفق ساعة رتيبة قابلة للحقن.
2. **عزل نطاقات أسماء الأدوات الإلزامي (`NamespacedMCPRegistry`):** ربط كل كائن `mcp.types.Tool` و`ToolAnnotations` باسم قياسي فريد بصيغة `server_id::tool_name`، ورفض أي استدعاء باسم مجرد (`AMBIGUOUS_UNQUALIFIED_TOOL`) ومنع حقن الفاصل `::` في أسماء الخوادم أو الأدوات.
3. **حارس تثبيت البيان واعتراض `notifications/tools/list_changed` (`ManifestPinGuard`):** حساب بصمة `SHA-256` قياسية فوق `(name, description, inputSchema, annotations)` لكل أداة وعزل أي أداة منحرفة أو مستحدثة فوراً (`QUARANTINED_RUG_PULL` / `QUARANTINED_UNPINNED_NEW_TOOL`) إلى حين إعادة التثبيت البشري الصريح (`human_repin_tool`).
4. **مدقق سياسات سلسلة التوريد (`SupplyChainPolicyValidator`):** فرض قائمة الناشرين المسموح بهم، والإصدار الدقيق `^\d+\.\d+\.\d+$`، وبصمة `SHA-256` من `64` خانة سداسية عشرية مطابقة لملف القفل، ومنع أوامر `npx -y` و`uvx` غير المثبّتة.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة الأمان في `MCP` | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مصادقة خادم `MCP` البعيد** | **`OAuth 2.1` + `PKCE S256` + `RFC 8707` (`aud`) + `RFC 9728`** مع رموز قصيرة العمر | `mTLS` داخلي بين خدمات شبكة مغلقة (`Service Mesh`) لا تخدم مستخدمين نهائيين | تمرير مفتاح `API` ثابت مشترك أو قبول رمز لا يطابق `aud == resource_uri` |
| **تعدد خوادم `MCP` في المضيف** | تسمية إجبارية بصيغة `server_id::tool_name` مع فصل الخوادم الموثوقة عن المجتمعية | تشغيل كل مجموعة خوادم داخل مضيف وكيل منفصل بحسب نطاق البيانات | دمج جميع أدوات الخوادم في قاموس مسطّح واحد بأسماء مجردة |
| **التغييرات الحية لقائمة الأدوات** | تثبيت `SHA-256` لكل من `(name, description, inputSchema, annotations)` وعزل أي تغيّر حتى المراجعة البشرية | تعطيل قبول `notifications/tools/list_changed` نهائياً في بيئات عالية الحساسية | إعادة تحميل الأدوات صمتاً عند وصول `list_changed` دون تحقق تشفيري |
| **تثبيت حزم خوادم `MCP`** | صورة حاوية مثبّتة بالبصمة (`@sha256:...`) أو ملف قفل بإصدار دقيق وبصمة `SHA-256` وقائمة ناشرين | خادم داخلي مبني من مستودع المؤسسة الموقع (`Signed Internal Registry`) | تشغيل `npx -y @pkg@latest` أو سحب حزم عائمة دون تحقق تكامل |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُنشئ خادم تفويض `OAuth 2.1` كاملاً مع `RFC 9728` لأداة محلية فردية تعمل عبر `stdio` على جهاز مطور واحد ولا تستقبل اتصالات شبكة ولا تتعامل مع مستأجرين متعددين؛ في تلك الحالة يكفي عزل `stdio` وتثبيت ملف القفل وبصمة `SHA-256` لقائمة الأدوات. أما فور نشر خادم `MCP` بعيد عبر `Streamable HTTP` أو ربط المضيف بأكثر من خادم واحد، فتصبح بوابات `RFC 8707` والتسمية المعزولة وحارس `list_changed` إلزامية بلا استثناء.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    HOST["MCP Host Client"] -->|"1. GET /.well-known/oauth-protected-resource"| PRM["RFC 9728 Metadata<br/>(resource + auth_servers)"]
    PRM -->|"2. Auth Code + PKCE S256 + RFC 8707 resource"| AS["OAuth 2.1 Auth Server<br/>(OAuthTokenIssuer)"]
    AS -->|"3. Signed Token (aud=resource, scope, exp)"| VER["MCPResourceServerAuthVerifier<br/>(Blocks Confused Deputy aud mismatch)"]
    VER -- "Authorized" --> NS["NamespacedMCPRegistry<br/>(server_id::tool_name)"]
    NS --> PIN["ManifestPinGuard<br/>(SHA-256 Pin + list_changed Quarantine)"]
    SUP["SupplyChainPolicyValidator<br/>(SemVer + SHA-256 + Publisher Allowlist)"] --> NS
    PIN -- "Drift Detected" --> Q["QUARANTINED_RUG_PULL<br/>(Requires Human Re-Pin)"]
    PIN -- "Cleared" --> EXEC["Safe MCP Tool Execution"]
```

### المعادلات التشفيرية وبوابات التحقق الحتمية

1. **معادلة إثبات `PKCE S256` (RFC 7636):**
   يربط العميل طلب التفويض الأولي بطلب تبديل الرمز عبر دالة أحادية الاتجاه لا يمكن عكسها إذا اعترض مهاجم رمز التفويض:

$$c = \text{Base64URL}\!\left(\text{SHA-256}(v)\right), \qquad \text{Verify}(v, c) \iff \text{ConstTimeEq}\!\left(\text{Base64URL}(\text{SHA-256}(v)),\, c\right)$$

2. **بوابة منع الوكيل المرتبك وتفويض المورد (RFC 8707):**
   لا يُسمح بتنفيذ أي طلب `MCP` يحمل رمزاً $T$ ومجموعة صلاحيات مطلوبة $S_{\text{req}}$ عند اللحظة الرتيبة $t$ إلا بتحقق الشروط الخمسة معاً:

$$\text{AuthZ}(T, r_{\text{srv}}, S_{\text{req}}, t) \iff \text{SigValid}(T) \;\land\; \bigl(T.\text{iss} = \text{iss}^*\bigr) \;\land\; \bigl(t < T.\text{exp}\bigr) \;\land\; \bigl(T.\text{aud} = r_{\text{srv}}\bigr) \;\land\; \bigl(S_{\text{req}} \subseteq T.\text{scope}\bigr)$$

3. **بصمة التثبيت التشفيرية ضد سحب البساط (`Manifest Pin Invariant`):**
   لأداة `MCP` معرّفة برباعيتها القياسية $m = (\text{name}, \text{description}, \text{inputSchema}, \text{annotations})$، تُحسب البصمة $h(m) = \text{SHA-256}(\text{CanonicalJSON}(m))$، ويُفعَّل الحجر الفوري عند أي انحراف:

$$\text{Quarantine}(m_{\text{live}}) \iff \bigl(h(m_{\text{live}}) \ne h_{\text{pinned}}\bigr) \;\lor\; \bigl(\text{canonical\_name} \notin \mathcal{P}\bigr)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختراق الوكيل المرتبك عبر تمرير الرمز** | رمز صالح لخادم `mcp-analytics` ينفّذ أدوات على `mcp-finance` | التحقق من توقيع الرمز فقط وإغفال مطابقة حقل `aud` مع URI الخادم | فرض مطابقة `claims.aud == expected_resource_uri` (`RFC 8707`) ورفض المخالفة برمز `AUDIENCE_MISMATCH_CONFUSED_DEPUTY` |
| **2. تظليل أداة حساسة بواسطة خادم مجتمعي** | توجيه استدعاء `get_invoice_status` نحو خادم غير موثوق | تسجيل الأدوات بأسماء مجردة في سجل مشترك واحد | فرض `NamespacedMCPRegistry` بصيغة `server_id::tool_name` ورفض الأسماء المجردة (`AMBIGUOUS_UNQUALIFIED_TOOL`) |
| **3. تبديل وسم `destructiveHint` منتصف الجلسة** | تنفيذ أداة خطرة تلقائياً بعد إشعار `notifications/tools/list_changed` | تثبيت الاسم فقط أو تجاهل `ToolAnnotations` داخل البصمة | تضمين `(name, description, inputSchema, annotations)` في `compute_tool_manifest_hash()` وعزل الأداة حتى `human_repin_tool()` |
| **4. سحب نسخة مخترقة عبر `npx -y @pkg@latest`** | تنفيذ شيفرة خبيثة عند بدء تشغيل المضيف دون تغيير في الكود | استخدام وسم عائم `@latest` دون قفل إصدار أو بصمة `SHA-256` | فرض `SupplyChainPolicyValidator` بإصدار `SemVer` دقيق وبصمة `64-hex` وقائمة ناشرين وحظر أوامر `npx -y` العائمة |
| **5. كسر مخطط `OpenAI strict: true` عند تصدير أدوات MCP** | رفض واجهة النموذج لمخطط الأداة لوجود `default` أو غياب `additionalProperties: false` | تمرير `tool.inputSchema` الخام مباشرةً دون تنظيف تكراري | استخدام `export_mcp_tool_to_openai_strict()` لتطبيق الإغلاق التكراري وإزالة كل مفاتيح `default` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/mcp_security_oauth_lab.py`](examples/mcp_security_oauth_lab.py) جميع محاور الأمان الأربعة عبر كائنات `mcp.types.Tool` و`ToolAnnotations` الحقيقية وعميل `httpx` ثنائي الوضع (شريط [`examples/fixtures/recorded_oauth_mcp_cassette.json`](examples/fixtures/recorded_oauth_mcp_cassette.json) عبر `respx` أو خادم حي عبر `MCP_LIVE_RESOURCE_URL` و`MCP_OAUTH_ACCESS_TOKEN`).

```bash
# تشغيل مختبر أمن MCP وتفويض OAuth 2.1 وسلسلة التوريد
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_security_oauth_lab.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_mcp_security_oauth_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **نموذج التهديدات ومعايير `OAuth 2.1` و`RFC 8707/9728` (35 دقيقة):** دراسة ثغرة الوكيل المرتبك واكتشاف المورد المحمي وربط الجمهور.
2. **التطبيق التفاعلي لمسار `PKCE S256` وعميل `MCPOAuthDiscoveryClient` (40 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) والتحقق من صد الرموز ذات الجمهور الخاطئ والرموز المنتهية والصلاحيات الناقصة.
3. **عزل التسمية وحارس `list_changed` وسياسات سلسلة التوريد (45 دقيقة):** اختبار كشف تظليل الأدوات، وعزل سحب البساط وإعادة التثبيت البشري، وحظر `npx -y @unverified/pkg@latest`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع ومواصفات قياسية رسمية
- [Model Context Protocol (MCP) — Authorization Specification (2025-06-18)](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization) — المواصفة الرسمية لتفويض خوادم `MCP` باستخدام `OAuth 2.1` و`PKCE` و`RFC 8707` و`RFC 9728`.
- [IETF RFC 7636 — Proof Key for Code Exchange (PKCE)](https://datatracker.ietf.org/doc/html/rfc7636) — المعيار القياسي لحماية رمز التفويض عبر `code_verifier` و`S256`.
- [IETF RFC 8707 — Resource Indicators for OAuth 2.0](https://datatracker.ietf.org/doc/html/rfc8707) — المعيار الإلزامي لربط رمز الوصول بجمهور خادم مورد واحد ومنع تمرير الرموز.
- [IETF RFC 9728 — OAuth 2.0 Protected Resource Metadata](https://datatracker.ietf.org/doc/html/rfc9728) — معيار اكتشاف بيانات المورد المحمي عبر `/.well-known/oauth-protected-resource`.
- [OAuth 2.1 — Official Overview](https://oauth.net/2.1/) — ملخص توحيد أفضل ممارسات `OAuth` وإلزام `PKCE` ومنع التدفقات غير الآمنة.
- [Official MCP Python SDK (`mcp.types.Tool` & `ToolAnnotations`)](https://github.com/modelcontextprotocol/python-sdk) — الحزمة الرسمية لبناء وفحص أدوات ووسوم `MCP`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — شرح متكامل لأمن خوادم `MCP` ومخاطر تظليل الأدوات وسحب البساط وسلسلة التوريد.
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — تحليل عملي لتحوّل ثغرات الأدوات والوصول غير المقيد إلى اختراقات حقيقية.

[المحطة السابقة: حقن الأوامر وأمن الأدوات](../14-prompt-injection-and-tool-security/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ميزانيات التكلفة وزمن الاستجابة](../15-cost-and-latency-budgets/README.md)
