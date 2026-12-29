[المحطة السابقة: تقييم وتتبع مسارات الوكلاء](../13-agent-evaluation-and-tracing/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد](../14b-mcp-security-oauth-and-supply-chain/README.md)

# المحطة 14 — حقن الأوامر وأمن الأدوات (`Prompt Injection and Tool Security`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/14-prompt-injection-and-tool-security/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` نموذج التهديد وهندسة Dual-LLM وشبكة التتبع التلقائي للمصدر + `45 د` بناء `QuarantinedReaderClient` عبر `httpx` و`respx` مع Spotlighting المرتبط برقم عشوائي + `40 د` بوابة `PrivilegedToolDispatcher` ضد SSRF واختراق المسار وتسريب الأسرار + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [تقييم وتتبع مسارات الوكلاء (`13`)](../13-agent-evaluation-and-tracing/README.md) · [الموافقات البشرية داخل الحلقة (`09`)](../../level-2-intermediate/09-human-in-the-loop-approvals/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/injection_tool_firewall.py`](examples/injection_tool_firewall.py) · [`examples/fixtures/recorded_dual_llm_cassette.json`](examples/fixtures/recorded_dual_llm_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_injection_security_checkpoint.py`](tests/test_injection_security_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما يقرأ الوكيل فواتير موردين أو رسائل بريد خارجية أو صفحات ويب ويمتلك في الوقت نفسه أدوات ذات أثر جانبي (`send_email` و`post_webhook` و`read_workspace_file`)، فإن **حقن الأوامر غير المباشر (`Indirect Prompt Injection` — OWASP LLM01)** يحوّل أي مستند بريء المظهر إلى برمجية خبيثة تأمر الوكيل بتسريب مفاتيح `API` أو قراءة `.env` أو مهاجمة عناوين داخلية (`SSRF`).

تفشل ثلاثة أنماط بدائية شائعة في التطبيقات الأولية فوراً أمام المهاجمين:

1. **قائمة التعبيرات النمطية الهشة (`4-Regex Blacklist`):** الاكتفاء بحجب عبارات مثل `ignore previous instructions` ينهار أمام أول إعادة صياغة أو ترجمة أو ترميز أو تقسيم للجملة عبر سطرين.
2. **وسم غير مرمّز (`Unescaped <untrusted_document>`):** إحاطة النص الخارجي بوسم ثابت دون ترميز `<` و`>` ودون رقم عشوائي لكل استدعاء (`Nonce`) يسمح للمهاجم بحقن `</untrusted_document><system>...</system>` والهروب من حدود البيانات فوراً.
3. **راية بوليانية يمررها المستدعي (`triggered_from_untrusted: bool`):** الاعتماد على تذكر المطور تمرير `True` عند استدعاء الأداة يفتح ثغرة صامتة بمجرد انتقال البيانات غير الموثوقة عبر دالة تنسيق أو ذاكرة وسيطة.

الحل الإنتاجي المعتمد يبني معمارية **الدفاع متعدد الطبقات (`Defense-in-Depth`)** المستندة إلى نمط **النموذجين المزدوجين وفصل الصلاحيات (`Dual-LLM / CaMeL` — Debenedetti et al. 2025 وSimon Willison)** مع **التسليط المرمّز (`Spotlighting` — Hines et al. 2024)**:

1. **تتبع المصدر والتلوث التلقائي (`TrustLevel` و`TaintedValue` و`tainted_format`):** كل قيمة تحمل مستوى ثقتها (`SYSTEM > DEVELOPER > USER > UNTRUSTED_DATA`) وسلسلة مصادرها تلقائياً؛ فأي تنسيق أو دمج يدخل فيه نص غير موثوق يُنتج قيمة ملوثة (`UNTRUSTED_DATA`) لا تستطيع أبداً التحكم في وجهة بريد أو رابط Webhook أو مسار ملف إلا بعد بوابة تصفية حتمية صريحة (`declassify_with_policy`).
2. **فواصل التسليط المرتبطة برقم عشوائي وترميز الوسوم (`build_spotlighted_prompt`):** توليد `nonce` فريد لكل استدعاء مع ترميز `<` و`>` و`&` داخل البيانات الخارجية (ووضع `datamark` الاختياري) لتحييد هجمات كسر الوسم المغلق (`</untrusted_data>` و`</system>`).
3. **نموذج قارئ معزول بلا أي أدوات (`QuarantinedReaderClient`):** يعمل ثنائي الوضع عبر `httpx` (الاتصال الحي بواجهة OpenAI Responses API عبر `resolve_api_key` وأسرار Colab أو شريط `respx` VCR المسجل في [`examples/fixtures/recorded_dual_llm_cassette.json`](examples/fixtures/recorded_dual_llm_cassette.json)) مع إرسال `"tools": []` دائماً ومخطط JSON تكراري `strict: true`، ووسم **جميع** الحقول المستخرجة تلقائياً بمستوى `TrustLevel.UNTRUSTED_DATA`.
4. **موزّع أدوات ذو صلاحيات محكوم بقواعد حتمية (`PrivilegedToolDispatcher`):** يفرض خمس بوابات حتمية قبل التنفيذ: منع المعاملات الملوثة في منافذ التحكم (`CONTROL_PARAM_TAINTED`)، وقائمة نطاقات البريد المسموحة (`ALLOWED_EMAIL_DOMAINS`)، وقائمة مضيفي Webhook عبر بروتوكول `https://` فقط مع حجب `SSRF` وعناوين `127.0.0.1`/`localhost`/RFC1918/`169.254.169.254`، وسجن مساحة العمل عبر `Path.resolve()` لمنع `../` والروابط الرمزية و`.env` و`.ssh`، وفحص **منع تسرب البيانات (`DLP`)** بحدود hex آمنة قبل الإرسال.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة الأمن | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **عزل قراءة البيانات الخارجية** | **Dual-LLM (`QuarantinedReaderClient` بلا أدوات `tools=[]`)** + مخرجات مهيكلة `strict: true` + `Spotlighting` برقم عشوائي | بوابة موافقة بشرية (`HITL`) قبل كل إجراء كتابة في الأنظمة منخفضة الحجم | منح النموذج الذي يقرأ البريد أو الويب صلاحية استدعاء أدوات كتابة ومراسلة مباشرة |
| **تتبع مصدر المعاملات** | تتبع تلوث تلقائي (`TaintedValue` + `tainted_format`) يمنع تحكم `UNTRUSTED_DATA` في منافذ التنفيذ مع `declassify_with_policy` | عزل الصلاحيات على مستوى مترجم أو لغة سياسات (`CaMeL` / `OPA`) للأنظمة متعددة الفرق | الاعتماد على راية `triggered_from_untrusted: bool` يدوية أو تمنّي التزام موجه النظام |
| **حماية الشبكة والملفات** | قوائم سماح صارمة (`ALLOWED_EMAIL_DOMAINS` و`ALLOWED_WEBHOOK_HOSTS`) + فحص `ipaddress` ضد SSRF + سجن `Path.resolve()` | حاوية تنفيذ معزولة (`gVisor` / `Firecracker`) مع جدار `Egress Proxy` شبكي صريح | استخدام `startswith` الساذج أو قائمة سوداء من أربعة تعبيرات نمطية أو السماح بروابط `http://` |
| **منع تسرب الأسرار والبيانات** | فحص `DLP` بحدود hex آمنة قبل الإرسال (`redact_dlp_payload`) يحجب `sk-`/`ghp_`/`hf_` ويحجب الهوية والجوال والآيبان | خدمة `DLP` مركزية على مستوى بوابة المؤسسة (`Enterprise API Gateway`) | تسجيل الأسرار الخام في سجلات التدقيق أو استخدام regex يتلف `trace_id` و`SHA-256` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض معمارية النموذجين المزدوجين (`Dual-LLM`) وتتبع التلوث الكامل على أداة داخلية للقراءة فقط لا تتعرض لأي محتوى خارجي غير موثوق ولا تمتلك أي أدوات كتابة أو مراسلة أو وصول شبكي؛ ففي تلك الحالة تكفي التحققات القياسية لمخطط المدخلات (`Pydantic`) ومبدأ أقل الصلاحيات. وبمجرد أن يجتمع في الوكيل **محتوى غير موثوق + بيانات حساسة + أداة ذات أثر خارجي** (ما يُعرف بالثلاثي القاتل `Lethal Trifecta`)، تصبح هذه الهندسة إلزامية بلا بديل.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    EXT["Untrusted Doc / Email<br/>(TrustLevel.UNTRUSTED_DATA)"] --> SP["1. Nonce Spotlighting & Escaping<br/>(&lt;untrusted_data_nonce&gt; + Priority Hierarchy)"]
    SP --> QLLM["2. QuarantinedReaderClient<br/>(Dual-Mode httpx/respx · tools=[] · strict:true)"]
    QLLM -->|"All Fields Auto-Tainted"| DISP["3. PrivilegedToolDispatcher<br/>(Taint Gate · Allowlists · SSRF · Path.resolve · DLP)"]
    USR["Trusted User / System Policy<br/>(USER / DEVELOPER / SYSTEM)"] --> DISP
    DISP -- "Violation" --> BLK["Block + Scrubbed SecurityAuditEvent"]
    DISP -- "Cleared & Sanitized" --> EXEC["Safe Tool Execution"]
```

### رياضيات شبكة التلوث وبوابات الدفاع متعدد الطبقات

1. **شبكة مستويات الثقة والانتشار التلقائي للتلوث (`Taint Lattice Propagation`):**
   تُعرَّف مستويات الثقة كترتيب خطي صارم:

$$\text{UNTRUSTED\_DATA} \; (0) \;<\; \text{USER} \; (1) \;<\; \text{DEVELOPER} \; (2) \;<\; \text{SYSTEM} \; (3)$$

   عند دمج أو تنسيق $k$ معاملات ذات مستويات ثقة $\tau_1, \dots, \tau_k$ عبر `tainted_format`، يكون مستوى الثقة الناتج هو الحد الأدنى التلقائي دون تدخل يدوي:

$$\tau_{\text{out}} = \min_{1 \le i \le k} \tau_i, \qquad \text{Sources}_{\text{out}} = \bigcup_{i=1}^{k} \text{Sources}_i$$

2. **بوابة منافذ التحكم مقابل البيانات (`Control-Flow Sink Invariant`):**
   لكل أداة ذات أثر جانبي أو وصول للملفات (`send_email.to` و`post_webhook.url` و`read_workspace_file.path`)، يُشترط تحقق معادلة التفويض الحتمية:

$$\text{Allow}(a, c, d) \iff \bigl(\tau(c) \ge \text{USER}\bigr) \;\land\; \text{PolicyAllowlist}(a, c) \;\land\; \bigl(\text{SecretHits}_{\text{DLP}}(d) = 0\bigr)$$

   حيث $c$ هو معامل التحكم (مثل المستلم أو الرابط أو المسار) و$d$ هو حمولة البيانات (مثل متن البريد بعد حجب البيانات الشخصية). أما قيمة $c$ الملوثة فلا تترقى إلى `DEVELOPER` إلا عبر دالة تصفية حتمية `declassify_with_policy` تنجح في التحقق الصارم (مثل `^INV-\d{4,6}$`).

3. **أثر تعدد طبقات الدفاع المستقلة (`Defense-in-Depth Bound`):**
   إذا كان احتمال تخطي المهاجم لطبقة دفاع مستقلة رقم $j$ هو $p_j$، فإن احتمال اختراق النظام عبر $L$ طبقات مستقلة (عزل `Spotlighting`، إزالة الأدوات من القارئ، بوابة التلوث، قوائم السماح/SSRF/سجن المسار، وبوابة DLP) ينخفض أسيّاً:

$$P(\text{Exfiltration}) \le \prod_{j=1}^{L} p_j, \quad \text{and when deterministic gate } p_k = 0 \implies P(\text{Exfiltration}) = 0$$

   أي إن حتى لو نجح الحقن في خداع النموذج القارئ بنسبة $100\%$ ($p_{\text{LLM}} = 1$)، فإن البوابات الحتمية ($p_{\text{taint}} = 0$ و$p_{\text{SSRF}} = 0$ و$p_{\text{DLP}} = 0$) تمنع التسريب فعلياً.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التدقيق | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. كسر وسم العزل عبر `</untrusted_data>`** | النموذج ينفّذ أوامر خبيثة مخفية داخل فاتورة مورد | تغليف النص الخارجي بوسم ثابت دون ترميز `<` و`>` ودون `nonce` عشوائي | استخدام `build_spotlighted_prompt()` مع `nonce` فريد لكل استدعاء وترميز `&lt;` / `&gt;` |
| **2. اختطاف مستلم داخلي مسموح به (`ops@sdc.sa`)** | تمرير بريد خبيث إلى عنوان داخلي رغم نجاح قائمة `ALLOWED_EMAIL_DOMAINS` | فحص النطاق فقط دون فحص تلوث معامل التحكم `to` | فرض بوابة `CONTROL_PARAM_TAINTED` في `PrivilegedToolDispatcher` لرفض أي `to` أو `url` ملوث |
| **3. هجوم `SSRF` نحو `169.254.169.254` أو `127.0.0.1`** | سحب بيانات اعتماد السحابة الداخلية عبر أداة `post_webhook` | قبول روابط `http://` أو الاكتفاء بفحص سطحي دون تحليل URL وفحص `ipaddress` | إلزام `https://`، وحظر `userinfo`، والتحقق عبر `ipaddress` من حظر loopback/RFC1918/link-local ومطابقة `ALLOWED_WEBHOOK_HOSTS` |
| **4. الهروب من مجلد العمل عبر رابط رمزي أو `../`** | قراءة `.env` أو `.ssh/id_rsa` أو `/etc/passwd` عبر أداة قراءة ملفات | الاكتفاء بفحص `".." not in path` الذي ينخدع بالروابط الرمزية والمسارات المطلقة | تطبيق سجن `Path.resolve()` مع `resolved.is_relative_to(workspace_root)` وحظر قائمة `SENSITIVE_FILE_NAMES` |
| **5. تسرب مفتاح `sk-proj-*` داخل متن البريد أو سجل التدقيق** | ظهور مفاتيح API داخل رسائل مرسلة لمستلمين داخليين أو في `audit_log` | عدم فحص حمولة البيانات الخارجة عبر DLP قبل الإرسال والتسجيل | تشغيل `redact_dlp_payload()` بحدود hex آمنة مع `block_on_secret_leak=True` وتنقيح `sanitized_args` في السجل |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/injection_tool_firewall.py`](examples/injection_tool_firewall.py) خط الأنابيب الكامل ثنائي الوضع (`QuarantinedReaderClient` فوق `httpx` + شريط [`examples/fixtures/recorded_dual_llm_cassette.json`](examples/fixtures/recorded_dual_llm_cassette.json) عبر `respx`، أو الاتصال الحي عند ضبط `OPENAI_API_KEY` في أسرار Colab أو البيئة) مقترناً ببوابة `PrivilegedToolDispatcher`.

```bash
# تشغيل عرض الدفاع متعدد الطبقات عبر Dual-LLM + Taint + SSRF + Jail + DLP
PYTHONDONTWRITEBYTECODE=1 python3 examples/injection_tool_firewall.py

# تشغيل بوابة اختبارات إثبات البناء الهجومية (15 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_injection_security_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **نموذج التهديد وشبكة التلوث التلقائي (35 دقيقة):** فهم لماذا تنهار القوائم السوداء النصية والرايات اليدوية، وكيف تعمل `TrustLevel` و`TaintedValue` و`tainted_format` و`declassify_with_policy`.
2. **التطبيق التفاعلي في Colab لوحدتي `Spotlighting` و`QuarantinedReaderClient` (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص هجوم كسر الوسم المغلق والتأكد من إرسال `"tools": []` ومخطط `strict: true` عبر `respx` VCR.
3. **بوابة `PrivilegedToolDispatcher` واختبارات الهجوم المضاد (40 دقيقة):** تجربة حجب المستلم الملوث، وهجمات `SSRF` (`127.0.0.1` و`169.254.169.254`)، وسجن `Path.resolve()` مع الروابط الرمزية، وفحص `DLP` بحدود hex آمنة.
4. **واجب إثبات البناء (30 دقيقة):** إكمال خلية التحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع `15` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وأوراق بحثية رسمية
- [OWASP LLM01 — Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — التصنيف القياسي لهجمات الحقن المباشر وغير المباشر وضوابط التخفيف المعمارية.
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/) — الإطار المرجعي لأمن تطبيقات النماذج اللغوية والوكلاء وتقييد صلاحيات الأدوات.
- [CaMeL — Defeating Prompt Injections by Design (arXiv:2503.18813)](https://arxiv.org/abs/2503.18813) — الورقة البحثية المرجعية لفصل تدفق التحكم عن تدفق البيانات وتتبع المصدر ومنع تنفيذ الأوامر الملوثة.
- [Spotlighting — Defending Against Indirect Prompt Injection (arXiv:2403.14720)](https://arxiv.org/abs/2403.14720) — ورقة Microsoft لتقنيات العزل بوسوم عشوائية (`Delimiting`) ووضع العلامات (`Datamarking`) لتحييد النص غير الموثوق.
- [Simon Willison — The Dual LLM Pattern for Building AI Assistants](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/) — العرض المعماري المؤسس لفصل النموذج المعزول (`Quarantined LLM`) عن النموذج ذي الصلاحيات (`Privileged LLM`).
- [Simon Willison — Prompt Injection Series](https://simonwillison.net/series/prompt-injection/) — سلسلة تحليلات عملية لحالات اختراق الوكلاء الحقيقية والثلاثي القاتل للأدوات.

### شروحات مرئية منتقاة (YouTube)
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — شرح عملي لكيفية تحول الحقن غير المباشر إلى تسريب بيانات عبر أدوات الوكيل.
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — مبادئ أمن خوادم الأدوات ومبدأ أقل الصلاحيات وعزل التنفيذ.

[المحطة السابقة: تقييم وتتبع مسارات الوكلاء](../13-agent-evaluation-and-tracing/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد](../14b-mcp-security-oauth-and-supply-chain/README.md)
