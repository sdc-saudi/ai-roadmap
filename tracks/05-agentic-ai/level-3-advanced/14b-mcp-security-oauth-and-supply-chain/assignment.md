# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد (`MCP Security, OAuth 2.1, and Supply Chain`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من محاور أمن `MCP` الأربعة في المحطة 14b: تفويض `OAuth 2.1 + PKCE S256 + RFC 8707/9728` وصد تمرير الرموز للوكيل المرتبك (`AUDIENCE_MISMATCH_CONFUSED_DEPUTY`) عبر `httpx` و`respx`، وعزل التسمية عبر الخوادم (`server_id::tool_name`) بكائنات `mcp.types.Tool` الحقيقية، واعتراض سحب البساط عند `notifications/tools/list_changed` مع إعادة التثبيت البشري الصريح، وتطبيق سياسات سلسلة التوريد ضد حزم `npx -y @unverified/pkg@latest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_mcp_security_oauth_checkpoint.py`](tests/test_mcp_security_oauth_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **`OAuth 2.1 + PKCE S256 + RFC 9728`** | استجابة `200` + رفض `400` للتحقق الفاشل | اكتشاف `/.well-known/oauth-protected-resource`، وتبادل رمز التفويض بربط `S256` و`resource`، ورفض `code_verifier` الخاطئ |
| **صد الوكيل المرتبك (`RFC 8707 aud`)** | رفض `401` حتمي `100%` | حجب أي رمز صادر لجمهور آخر (`AUDIENCE_MISMATCH_CONFUSED_DEPUTY`) أو منتهي الصلاحية (`TOKEN_EXPIRED`) أو ناقص الصلاحية (`INSUFFICIENT_SCOPE`) أو بتوقيع مزوّر |
| **عزل التسمية ضد تظليل الأدوات** | `0` استدعاءات مجردة | كشف التصادم بين `trusted-finance` و`untrusted-community`، ورفض الاسم المجرد (`AMBIGUOUS_UNQUALIFIED_TOOL`) وحقن `::` |
| **اعتراض سحب البساط (`list_changed`)** | حجر فوري + إعادة تثبيت بشري | كشف التعديل في `description` و`inputSchema` و`annotations`، وفرض `QUARANTINED_RUG_PULL` حتى `human_repin_tool()` ببصمة مطابقة |
| **سياسات سلسلة التوريد وحظر `npx -y`** | قبول المثبّت + رفض العائم | السماح بالإصدار الدلالي الدقيق مع بصمة `64-hex` وناشر موثوق، ورفض `@latest` والناشر غير الموثوق وتضارب البصمة |
| **تصدير `OpenAI strict: true` وحجب `DLP`** | `0` مفاتيح `default` + سلامة `SHA-256` | إغلاق `additionalProperties: false` تكرارياً وإزالة `default`، وحجب الأسرار والهوية والجوال والآيبان بحدود hex آمنة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص مسار `RFC 9728 + PKCE S256` وصد الوكيل المرتبك (10 دقائق)
افحص `MCPOAuthDiscoveryClient` و`MCPResourceServerAuthVerifier` في [`examples/mcp_security_oauth_lab.py`](examples/mcp_security_oauth_lab.py) وتأكد من:
1. أن كل رمز وصول صادر يحمل `aud` مطابقاً لقيمة `resource` المكتشفة من `/.well-known/oauth-protected-resource` في [`examples/fixtures/recorded_oauth_mcp_cassette.json`](examples/fixtures/recorded_oauth_mcp_cassette.json).
2. أن إعادة إرسال رمز صادر لمورد `https://mcp-analytics.sdc.sa/mcp` نحو `https://mcp-finance.sdc.sa/mcp` يُرفض فوراً بحالة `401` ورمز `AUDIENCE_MISMATCH_CONFUSED_DEPUTY`.

### المهمة 2 — التحقق من عزل التسمية وحارس سحب البساط وسلسلة التوريد (10 دقائق)
شغّل [`examples/mcp_security_oauth_lab.py`](examples/mcp_security_oauth_lab.py) وراجع:
1. كيف يفصل `NamespacedMCPRegistry` بين `trusted-finance::get_invoice_status` و`untrusted-community::get_invoice_status` ويرفض الاستدعاء المجرد `get_invoice_status`.
2. كيف يعزل `ManifestPinGuard` الأداة فور تعديل `description` أو `inputSchema` أو `ToolAnnotations` عبر `notifications/tools/list_changed`.
3. كيف يرفض `SupplyChainPolicyValidator` أمر `npx -y @unverified/mcp-invoice-helper@latest` بأربعة رموز مخالفة واضحة.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`mcp_hardening_audit_challenge`):
1. اصنع ساعة وهمية رتيبة وأصدر رمزاً عبر `OAuthTokenIssuer` بصلاحية `30` ثانية، ثم قدّم الساعة `35` ثانية وتحقق من رفض `MCPResourceServerAuthVerifier` له برمز `TOKEN_EXPIRED`.
2. أطلق إشعار `notifications/tools/list_changed` يحمل أداة جديدة غير مثبّتة، وتحقق من عزلها برمز `QUARANTINED_UNPINNED_NEW_TOOL`.
3. مرّر مواصفة حزمة تستخدم `npx -y @sdc-verified/mcp-finance-server@latest` إلى `SupplyChainPolicyValidator` وتأكد من حجبها برمزي `FLOATING_VERSION_SPEC` و`UNPINNED_NPX_OR_UVX_COMMAND`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/mcp_security_oauth_lab.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_mcp_security_oauth_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 15

- [ ] التحقق من `OAuth 2.1 + PKCE S256 + RFC 8707 + RFC 9728` وصد الوكيل المرتبك والرموز المنتهية.
- [ ] التحقق من عزل أسماء الأدوات `server_id::tool_name` وحارس `ManifestPinGuard` عند `notifications/tools/list_changed`.
- [ ] التحقق من سياسات سلسلة التوريد ومنع حزم `npx -y @unverified/pkg@latest`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_mcp_security_oauth_checkpoint.py`](tests/test_mcp_security_oauth_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
