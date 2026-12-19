# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | خوادم FastMCP وأمن بروتوكول MCP

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الموضوعي من تشغيل خادم `FastMCP` حقيقي عبر طبقة النقل `stdio` بجميع البدائيات الثلاث ومخططات معاملات مسطّحة، مع اجتياز جميع اختبارات الأمن العدائية آلياً عبر `pytest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند اجتياز جميع البوابات التالية بنسبة `100%` في [`tests/test_mcp_checkpoint.py`](tests/test_mcp_checkpoint.py):

| البوابة الاختبارية | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **1. دورة حياة `stdio` حقيقية** | `100% pass` | تشغيل `examples/mcp_ops_server.py` كعملية فرعية عبر `stdio_client` و`ClientSession` والتحقق من `initialize` و`Tools` و`Resources` و`ResourceTemplates` و`Prompts` دون أي تلوث على `stdout` |
| **2. مخططات أدوات مسطّحة (`Flat Schemas`)** | `0 params wrappers` | فحص `inputSchema["properties"]` لكل أداة من `list_tools()` للتأكد من وجود مفاتيح مسطّحة (`service`، `reason`، `approval_ticket`، `dry_run`) وعدم وجود مفتاح تغليف `params`، ونجاح `call_tool("get_service_health", {"service": "billing-api"})` |
| **3. صد تسميم الأدوات (`Tool Poisoning`)** | `100% blocked` | رفض الأوصاف التي تحوي تعليمات حقن (`<IMPORTANT>`، `~/.env`) أو محارف Unicode مخفية (`\u202e`، `\u200b`) سواء في الاسم أو الوصف أو الحقول المتداخلة داخل `inputSchema` |
| **4. صد سحب البساط (`Rug-Pull`)** | `100% blocked` | تثبيت بصمة `SHA-256` عبر `ToolSchemaPinStore` واكتشاف أي تعديل لاحق في الوصف أو مخطط المعاملات برفع `RugPullDetectedError` |
| **5. تفويض `OAuth 2.1 / RFC 8707`** | `100% enforced` | رفض جمهور (`aud`) غير مطابق (`Confused Deputy`)، ومنع رمز `ops:read` من استدعاء `restart_service` (`ops:restart`)، ورفض أي أداة خارج القائمة البيضاء |
| **6. اجتياز المسار والتحقق الصارم وسقف `8 KB`** | `100% enforced` | حظر `runbooks://../../etc/passwd` و`ops://services/../../etc/passwd/status` في العميل والخادم، ورفض مدخلات `Pydantic v2` غير الصالحة (`extra="forbid"`)، وفرض سقف `8192` بايت على الطلبات والردود |
| **7. زمن التنفيذ دون اتصال** | `< 10s` | تشغيل حزمة `pytest` كاملة حتمياً دون أي مفاتيح API أو اتصالات خارجية |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة خادم `FastMCP` وعزل `stdout` (10 دقائق)
افحص [`examples/mcp_ops_server.py`](examples/mcp_ops_server.py) و[`examples/mcp_client_demo.py`](examples/mcp_client_demo.py)، وتأكد من الآتي:
1. توجيه جميع سجلات Python نحو `sys.stderr` حصراً وعدم وجود أي `print()` نحو `sys.stdout`.
2. تعريف أدوات `get_service_health` و`restart_service` بمعاملات مسطّحة عبر `Annotated[..., Field(...)]` مع وسوم `ToolAnnotations` دقيقة، والتحقق الداخلي بنماذج `ServiceQueryInput` و`RestartServiceInput` (`ConfigDict(extra="forbid")`).
3. كشف الموارد الثابتة (`runbooks://oncall-escalation` و`runbooks://sev1-checklist`) وقوالب الموارد (`ops://services/{service}/status` و`runbooks://{slug}`) مع حماية قائمة بيضاء صارمة، إضافة لقالب الموجه `triage_sev1_incident`.

### المهمة 2 — التحقق من مصفوفة الدفاعات العدائية (15 دقيقة)
راجع [`examples/mcp_security_guard.py`](examples/mcp_security_guard.py) وشغّل الاختبارات العدائية للتحقق من سلوك الفشل الآمن (`Fail-Closed`) لكل هجوم:

| الحالة العدائية | المدخل الخبيث | الاستثناء الإلزامي |
| :--- | :--- | :--- |
| **تسميم أداة بتوجيهات مخفية أو Bidi** | وصف يحوي `<IMPORTANT>...~/.env` أو `\u202e` أو وصف معامل متداخل في `inputSchema` | `ToolPoisoningError` |
| **تغيير وصف أو مخطط بعد الاعتماد** | تعديل جملة واحدة أو إضافة حقل إلى `inputSchema` بعد `pin_store.pin()` | `RugPullDetectedError` |
| **وكيل مرتبك بجمهور خاطئ (`aud`)** | رمز يحمل `audience="https://untrusted-server.example/mcp"` حتى مع صلاحيات كاملة | `PermissionError` |
| **تصعيد صلاحيات (`Scope Escalation`)** | استدعاء `restart_service` برمز يحمل `ops:read` فقط | `PermissionError` |
| **اجتياز مسار الموارد (`Path Traversal`)** | `runbooks://../../etc/passwd` أو `runbooks://%2e%2e/secret` | `ResourceAccessError` (`ValueError`) |
| **مدخلات غير صالحة وحمولة تتجاوز `8 KB`** | `service="billing; rm -rf /"` أو حقل زائد `admin=True` أو رد بحجم `8193` بايت | `ValidationError` / `PayloadTooLargeError` |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الخامس**:
1. أضف أداة قراءة مسطّحة باسم `list_recent_incidents(service, limit=5)` بحدود `Pydantic v2` صارمة (`limit: Annotated[int, Field(ge=1, le=20)]`) ووسوم `ToolAnnotations(readOnlyHint=True, destructiveHint=False)`.
2. سجّل سياستها داخل `CapabilityEnforcer` بنطاق `ops:read` وتحقق عبر `ToolSchemaPinStore` أن إضافتها تغيّر بصمة `SHA-256` حتى تُعاد الموافقة الصريحة عليها.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_security_guard.py
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_client_demo.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_mcp_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `08`

- [ ] نجاح تشغيل [`examples/mcp_client_demo.py`](examples/mcp_client_demo.py) عبر عمليتين فعليتين على `stdio` مع ظهور جميع البدائيات الثلاث.
- [ ] التحقق من أن `list_tools()` يعيد معاملات مسطّحة (`service`، `reason`، `approval_ticket`، `dry_run`) دون تغليف `params`.
- [ ] اجتياز جميع اختبارات [`tests/test_mcp_checkpoint.py`](tests/test_mcp_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
