[المحطة السابقة: التنسيق الإنتاجي الموثوق](../16-reliable-production-orchestration/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الرصد وإدارة الحوادث](../18-observability-and-incident-handling/README.md)

# المحطة 17 — الصلاحيات والعزل الأمني الحقيقي (`Permissions and Sandboxing`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/17-permissions-and-sandboxing/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` تفكيك خرافة العزل النصي ومعمارية الدفاع المتعدد الطبقات + `45 د` بناء حماية `SSRF` ضد إعادة ربط `DNS` وإعادة التوجيه `302` وعزل المسار ضد `Symlink` + `45 د` تنفيذ صندوق العملية الفرعية المعزولة `python -I` ومقارنة `Docker` و`gVisor` و`Firecracker` + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [التنسيق الإنتاجي الموثوق (`16`)](../16-reliable-production-orchestration/README.md) · [أمن خوادم `MCP` وتفويض `OAuth 2.1` وسلسلة التوريد (`14b`)](../../level-3-advanced/14b-mcp-security-oauth-and-supply-chain/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) · [`assignment.md`](assignment.md) · [`tests/test_permissions_sandboxing_checkpoint.py`](tests/test_permissions_sandboxing_checkpoint.py) |

## المشكلة الهندسية وتفكيك خرافة «العزل النصي»

يقع كثير من مطوّري الوكلاء في مغالطة خطيرة حين يسمّون بضع عبارات `if` تفحص السلاسل النصية (`if ".." in path` أو `if "127.0.0.1" in url`) بأنها **«صندوق عزل (`Sandbox`)»**. فحص السلاسل النصية هو مجرد **طبقة تحقق أولية في التطبيق (`Application Validation`)** ولا يوفّر أي عزل حقيقي على مستوى نظام التشغيل أو النواة أو الشبكة؛ وبمفرده ينهار أمام أربعة هجمات إنتاجية كلاسيكية:

1. **هروب الروابط الرمزية (`Symlink Escape`):** مسار يبدو بريئاً نصياً مثل `notes/leak.md` لا يحتوي على `..` إطلاقاً، لكنه رابط رمزي على القرص يشير إلى ملف أسرار خارج مجلد العمل؛ لا يكشفه إلا التوحيد القانوني عبر `Path.resolve().is_relative_to(workspace_dir)`.
2. **إعادة ربط `DNS` وعناوين `IPv4-Mapped IPv6` (`DNS Rebinding & ::ffff:`):** السماح بنطاق موثوق دون تحليل سجلات `A`/`AAAA` قبل الاتصال يترك ثغرة قاتلة إذا أشار السجل إلى `169.254.169.254` أو `fc00::/7` أو `::ffff:169.254.169.254`، أو غيّر المهاجم العنوان بين لحظة الفحص ولحظة الاتصال (`TOCTOU`).
3. **تجاوز `SSRF` عبر إعادة التوجيه `HTTP 302`:** حتى لو كان النطاق الأول عاماً ومسموحاً به، قد يعيد رد `302 Found` بترويسة `Location: http://169.254.169.254/latest/meta-data/` فيتبعه عميل `HTTP` تلقائياً ويسرق بيانات اعتماد السحابة ما لم يُفرض `follow_redirects=False` صراحةً.
4. **تنفيذ شيفرة غير موثوقة داخل نفس العملية (`In-Process Execution`):** تشغيل مقتطفات يولّدها النموذج داخل عملية الوكيل نفسها يكشف متغيرات البيئة (`OPENAI_API_KEY` ومفاتيح قواعد البيانات) ويسمح باستنزاف المعالج والذاكرة والقرص بلا قيود.

لهذا يفصل [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) بين **أربع طبقات دفاع متعمّق (`Defense-in-Depth`)** واضحة الحدود:

1. **الطبقة الأولى — تفويض الأدوار بالحد الأدنى (`RBAC`):** جدول `ROLE_PERMISSIONS` (`viewer` و`operator` و`admin`) وسياسة الامتدادات المسموحة للكتابة (`ALLOWED_WRITE_EXTENSIONS`).
2. **الطبقة الثانية — تقييد المسار القانوني وحماية `SSRF` الشبكية:**
   - فحص `Path.resolve().is_relative_to(workspace_dir)` لصدّ `../` والبايت الصفري `\x00` والمسارات المطلقة والروابط الرمزية الهاربة فعلياً على القرص.
   - `validate_and_pin_url` و`SSRFSafeHttpClient` فوق `httpx.Client(follow_redirects=False)` مع محلّل `DNS` قابل للحقن (افتراضياً `socket.getaddrinfo`) يحظر `RFC 1918` و`127.0.0.0/8` و`::1` و`169.254.0.0/16` و`fe80::/10` و`fc00::/7` و`0.0.0.0/8` و`::ffff:169.254.169.254` عبر فك `ip.ipv4_mapped`، ويرفض جميع تحويلات `301`/`302`/`303`/`307`/`308`.
3. **الطبقة الثالثة — عزل حقيقي بعملية فرعية على مستوى نظام التشغيل (`IsolatedSubprocessSandbox`):**
   - تشغيل شيفرات بايثون غير الموثوقة عبر `subprocess.run([sys.executable, "-I", script_path])` داخل مجلد مؤقت معزول (`tempfile.TemporaryDirectory`) مع مسح كامل لمتغيرات البيئة (`env={}` لمنع تسرب أسرار المضيف)، وتطبيق حدود موارد `POSIX` عبر `resource.setrlimit` (`RLIMIT_CPU` و`RLIMIT_FSIZE` و`RLIMIT_AS` بحماية متدرجة داخل الحاويات)، وإنهاء إجباري بالمهلة الزمنية (`subprocess.TimeoutExpired`).
4. **الطبقة الرابعة — مواصفات العزل الإنتاجي للحاويات والنوى والآلات المصغّرة (`Pydantic` v2):**
   - نماذج مهيكلة مولّدة لأعلام التشغيل الفعلية: `DockerSandboxSpec` (`--network=none` و`--read-only` و`--cap-drop=ALL` و`--pids-limit=64` و`--security-opt=no-new-privileges:true`)، و`GVisorSandboxSpec` (`--runtime=runsc`)، و`MicroVMSandboxSpec` (`Firecracker` / `E2B`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| مستوى العزل | التوصية الافتراضية (أواخر 2026) | زمن الإقلاع ونطاق الاستخدام | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنفيذ شيفرة غير موثوقة (`Multi-Tenant Code Exec`)** | **آلة افتراضية مصغّرة (`Firecracker` / `E2B` MicroVM)** بنواة ضيف مستقلة و`rootfs` للقراءة فقط وسياسة `deny_all` | `~125ms` — مثالي لوكلاء البرمجة متعددِي المستأجرين وتنفيذ شيفرات مجهولة المصدر | الاكتفاء بحاوية `Docker` قياسية مشتركة النواة لتشغيل شيفرات مستخدمين متنافسين |
| **أدوات الوكيل داخل عنقود موحّد (`Kubernetes` / خدمات داخلية)** | **حاوية معزولة بنواة مستخدم `gVisor` (`--runtime=runsc`)** مع `--network=none` و`--cap-drop=ALL` و`--read-only` | `~50–100ms` — توازن قوي بين عزل نداءات النظام وكثافة التشغيل | تشغيل الحاوية بصلاحية `root` أو إبقاء `--network=bridge` مفتوحاً نحو `169.254.169.254` |
| **أدوات تحليل محلية سريعة منخفضة المخاطر** | **عملية فرعية معزولة (`python -I` + `env={}` + `rlimit` + `timeout`)** مسبوقة ببوابة `RBAC` وحجز مسار قانوني | `~15–30ms` — مناسب للاختبارات المحلية وأدوات حسابية معزولة غير متعددة المستأجرين | استخدام التقييم المباشر داخل نفس العملية أو تمرير `os.environ` كامل للمهمة الفرعية |
| **خروج الشبكة (`Outbound HTTP Egress`)** | **وكيل خروج مركزي (`Egress Proxy`)** + حظر `DNS` الخاص + `follow_redirects=False` + قائمة سماح مضيّقة | `~1ms` إضافية — يمنع تسريب بيانات تعريف السحابة وهجمات `SSRF` | الاعتماد على فحص نص الرابط فقط دون فحص العناوين المحلّلة وتعطيل إعادة التوجيه |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تعتمد على `IsolatedSubprocessSandbox` وحده كحدّ أمان نهائي لتشغيل شيفرات مستخدمين خارجيين مجهولين في بيئة متعددة المستأجرين (`Multi-Tenant Production`)؛ فعملية `subprocess` لا تزال تتشارك نواة نظام التشغيل ونظام الملفات المضيف مع العملية الأم. في الإنتاج متعدد المستأجرين انقل التنفيذ دوماً إلى `gVisor` (`--runtime=runsc`) أو آلة مصغّرة `Firecracker`/`E2B`، واجعل `RBAC` و`SSRF` والعملية الفرعية خطوط دفاع إضافية لا بديلاً عن عزل النواة.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    CALL["Agent Tool Invocation<br/>(role / tool / target / code)"] --> L1{"Layer 1: RBAC Policy<br/>ROLE_PERMISSIONS"}
    L1 -- "Denied" --> D1["Block: RBAC"]
    L1 -- "Allowed" --> L2{"Layer 2: App Confinement<br/>Canonical Path / SSRF DNS + 302"}
    L2 -- "Traversal / Symlink Escape" --> D2A["Block: WORKSPACE_FS"]
    L2 -- "Private / IMDS / ::ffff: / Rebind" --> D2B["Block: SSRF_DNS"]
    L2 -- "301/302/303/307/308 Redirect" --> D2C["Block: HTTP_REDIRECT"]
    L2 -- "Validated Target" --> L3["Layer 3: OS Subprocess Sandbox<br/>python -I · env={} · rlimit · timeout"]
    L3 --> L4["Layer 4: Production Isolation Spec<br/>Docker Hardened / gVisor runsc / Firecracker MicroVM"]
```

### المعادلات المعمارية للدفاع المتعمّق ونصف قطر الانفجار

1. **احتمالية الاختراق الكلي في الدفاع المتعدد الطبقات (`Defense-in-Depth Bypass Bound`):**
   عندما تكون الطبقات الأربعة مستقلة آلياً (تفويض `RBAC`، فحص المسار و`SSRF`، عزل العملية الفرعية، وعزل النواة/الآلة المصغّرة)، يتقلص الحد الأعلى لاحتمالية النجاح الكامل للهجوم بضرب احتمالات تجاوز كل طبقة:

$$P_{\text{compromise}} \le \prod_{j=1}^{4} p_j = p_{\text{RBAC}} \cdot p_{\text{app-guard}} \cdot p_{\text{OS-jail}} \cdot p_{\text{microVM}}$$

   الاعتماد على طبقة تحقق نصي واحدة يترك $P_{\text{compromise}} = p_{\text{app-guard}}$ مكشوفاً بالكامل عند أول رابط رمزي أو إعادة توجيه `302`.

2. **حصر نصف قطر الانفجار (`Blast-Radius Bounding`):**
   يُقاس الأثر الأقصى لأي أداة مخترَقة باتحاد أربعة حدود مقيّدة صراحةً في المعمارية:

$$R_{\text{blast}} = \text{Scope}_{\text{FS}}(\text{workspace}) \cup \text{Egress}_{\text{net}}(\text{allowlist} \setminus \text{RFC1918/IMDS}) \cup \text{Secrets}_{\text{env}}(\emptyset) \cup \text{Quota}_{\text{CPU/FSIZE/AS}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التدقيق | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. هروب عبر رابط رمزي (`Symlink Escape`)** | قراءة ملفات خارج مجلد العمل رغم حظر `..` | فحص السلسلة النصية للمسار فقط دون تحليل الروابط على القرص | تطبيق `(workspace / rel_path).resolve().is_relative_to(workspace)` والتحقق بعد الحل القانوني |
| **2. سرقة بيانات السحابة عبر `HTTP 302`** | طلب نحو نطاق مسموح ينتهي بقراءة `169.254.169.254` | تفعيل متابعة التحويلات تلقائياً في عميل `HTTP` | فرض `httpx.Client(follow_redirects=False)` ورفض كل ردود `301`/`302`/`303`/`307`/`308` صراحةً |
| **3. تجاوز حظر `IPv4` عبر `::ffff:169.254.169.254`** | نفاذ عنوان خاص مرمّز داخل `IPv6` من مرشح بدائي | فحص `is_link_local` على عنوان `IPv6` المغلّف دون فك `ipv4_mapped` | فحص `ip.ipv4_mapped` تكرارياً وحظر كل عنوان غير عالمي (`not ip.is_global`) في `is_blocked_ip()` |
| **4. هجوم إعادة ربط `DNS` (`TOCTOU DNS Rebinding`)** | فشل الحماية رغم أن الاستعلام الأول أعاد عنواناً عاماً | الفصل الزمني بين استعلام التحقق واتصال الشبكة الفعلي أو تجاهل السجلات المختلطة | فحص جميع سجلات `A`/`AAAA` وتثبيت العنوان المحقّق وإعادة التحقق قبل الإرسال واستخدام وكيل خروج |
| **5. تسرب أسرار المضيف وتجمّد المعالج في تنفيذ الشيفرات** | استخراج مفاتيح `API` من `os.environ` أو تعليق الخادم بحلقة لا نهائية | توريث بيئة العملية الأم وتشغيل شيفرة بلا حدود موارد أو مهلة | تشغيل `python -I` ببيئة فارغة `env={}` وحدود `RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_AS` ومهلة قتل حتمية |

---

## التطبيق العملي (`Colab` + محلياً)

يختبر [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) جميع الطبقات الأربع عملياً: مصفوفة `RBAC`، وهروب رابط رمزي فعلي على القرص، وإعادة ربط `DNS`، وعنوان `::ffff:169.254.169.254`، ورفض إعادة توجيه `HTTP 302` عبر `respx`، وعزل عملية `python -I` الفرعية مع التحقق من خلو البيئة من الأسرار وإنهاء حلقة معالج لا نهائية خلال `0.25s`، وتوليد مواصفات `Docker` و`gVisor` و`Firecracker`.

```bash
# تشغيل محرك الصلاحيات والعزل الأمني المتعدد الطبقات
PYTHONDONTWRITEBYTECODE=1 python3 examples/rbac_sandbox_guard.py

# تشغيل بوابة اختبارات إثبات البناء (28 اختباراً حتمياً في أقل من ثانية)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_permissions_sandboxing_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **تفكيك خرافة العزل النصي ومعمارية الدفاع المتعمّق (30 دقيقة):** التمييز بين التحقق التطبيقي وعزل نظام التشغيل وعزل النواة والآلات المصغّرة.
2. **حماية `SSRF` ضد `DNS Rebinding` و`302` وعزل الروابط الرمزية (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) واختبار `validate_and_pin_url` و`SSRFSafeHttpClient` و`ToolSandbox`.
3. **تشغيل العملية الفرعية المعزولة ومقارنة `Docker`/`gVisor`/`Firecracker` (45 دقيقة):** فحص سلوك `python -I` مع `env={}` و`resource.setrlimit` ومهلة القتل، ومراجعة أعلام الحاويات المحصّنة.
4. **واجب إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع اختبارات `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [OWASP GenAI — LLM Top 10 (Excessive Agency)](https://genai.owasp.org/llm-top-10/) — تصنيف مخاطر الصلاحيات المفرطة وضوابط التفويض وتقييد أدوات الوكلاء.
- [OWASP Top 10 — A10:2021 Server-Side Request Forgery (SSRF)](https://owasp.org/Top10/A10_2021-Server-Side_Request_Forgery_%28SSRF%29/) — أنماط استغلال `SSRF` وإعادة التوجيه وبيانات تعريف السحابة وآليات الصد المعمارية.
- [Python Docs — `ipaddress` Module](https://docs.python.org/3/library/ipaddress.html) — تصنيف الشبكات الخاصة وعناوين `IPv6` وفك `ipv4_mapped` قياسياً في بايثون.
- [Python Docs — `subprocess` Management](https://docs.python.org/3/library/subprocess.html) — تشغيل العمليات الفرعية الآمنة وعزل المتغيرات والمهل الزمنية في بايثون.
- [Docker Docs — Engine Security](https://docs.docker.com/engine/security/) — تقليص الامتيازات (`--cap-drop=ALL`) ونظام الملفات للقراءة فقط وعزل الشبكة في الحاويات.
- [gVisor Documentation](https://gvisor.dev/docs/) — نواة مساحة المستخدم (`runsc`) لاعتراض نداءات النظام وتقليص سطح الهجوم على النواة.
- [Firecracker MicroVM](https://firecracker-microvm.github.io/) — العزل العتادي السريع بالآلات المصغّرة لتشغيل الشيفرات غير الموثوقة متعددة المستأجرين.
- [MCP Official Python SDK (GitHub)](https://github.com/modelcontextprotocol/python-sdk) — تصميم خوادم الأدوات بمبدأ الصلاحية الدنيا وعزل التنفيذ.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — أمن الوكلاء وعزل تنفيذ الأدوات وحماية الأسرار في الإنتاج.
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — كيف يتحوّل حقن الأوامر إلى استغلال للأدوات ولماذا يُعدّ العزل المتعدد الطبقات إلزامياً.

[المحطة السابقة: التنسيق الإنتاجي الموثوق](../16-reliable-production-orchestration/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الرصد وإدارة الحوادث](../18-observability-and-incident-handling/README.md)
