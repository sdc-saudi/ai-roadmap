[المحطة السابقة: المراقبة والتعامل مع الحوادث](../18-observability-and-incident-handling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: وكلاء البرمجة واستخدام الحاسوب](../19b-coding-and-computer-use-agents/README.md)

# المحطة 19 — الحوكمة وسجلات التدقيق (`Governance and Audit Trails`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الصيغة التعليمية** | دراسة حالة وورقة عمل تطبيقية (`Case Study Worksheet` — دون دفتر `notebook.ipynb`) |
| **الوقت الواقعي** | **105 دقيقة** (`25 د` أطر الحوكمة `SDAIA PDPL` و`EU AI Act` و`NIST AI RMF` وسلسلة المساءلة + `35 د` بناء وتحليل سجل `.jsonl` الدائم بسلسلة `SHA-256` وتوقيع `HMAC-SHA256` وتدوير `key_id` + `25 د` استكمال ورقة عمل دراسة الحالة `worksheet.md` + `20 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المراقبة والتعامل مع الحوادث (`18`)](../18-observability-and-incident-handling/README.md) · [الصلاحيات والعزل الأمني (`17`)](../17-permissions-and-sandboxing/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `pytest>=8.0` (مع وحدات المكتبة القياسية `hashlib` و`hmac` و`json` و`re` و`pathlib`) |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) · [`assignment.md`](assignment.md) · [`tests/test_audit_ledger_checkpoint.py`](tests/test_audit_ledger_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في القطاعات المنظّمة كالتقنية المالية والرعاية الصحية والخدمات الحكومية لا يكفي أن يُظهر الوكيل دقة عالية؛ بل تطلب جهات التدقيق الداخلي والجهات الرقابية إثباتاً تشفيرياً وتنظيمياً يوضح **من الإنسان المبادر أو الموافق، وأي وكيل فُوّض بالتنفيذ، وأي أداة نُفّذت، ومتى حدث ذلك، مع دليل رياضي قاطع بأن السجل لم يُعدّل ولم يُحذف منه سطر ولم يُقتطع ذيله بعد كتابته**.

تنهار ثلاث ممارسات بدائية عند أول مراجعة أمنية أو رقابية حقيقية:

1. **سلسلة `SHA-256` غير موقّعة بمفتاح (`Hash-Only Chain`):** إذا اخترق مهاجم الخادم ووصل إلى ملف السجل فيمكنه تعديل القيد رقم `2` ثم إعادة حساب `entry_hash` لكل القيود اللاحقة دون أن تكتشف الخوارزمية التزوير.
2. **غياب الحماية ضد اقتطاع الذيل (`Silent Tail Truncation`):** حذف آخر سطرين من نهاية ملف السجل يترك جميع الروابط `prev_hash -> entry_hash` للأسطر السابقة سليمة ظاهرياً ما لم تُتحقق السلسلة أمام نقطة فحص موقّعة منفصلة (`LedgerCheckpoint` / `checkpoint_head_hash`).
3. **حفظ السجلات بالذاكرة أو بتعبيرات تنقيح غير آمنة للست عشري:** فقدان السجل عند إعادة التشغيل يُلغي قيمته الرقابية، كما أن تعبيرات `PII` الساذجة تُفسد معرّفات التتبع `trace_id` وبصمات `SHA-256` أو تترك الهوية الوطنية والآيبان والمفاتيح ذات الشرطات (`sk-proj-` و`sk-ant-`) مكشوفة.

الحل الإنتاجي المعتمد في [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) يبني **سجل تدقيق دائم وموقّع بصيغة `.jsonl` (`SignedAuditLedger`)**:

1. **استمرارية على القرص وترابط تشفيري مزدوج (`SHA-256` + `HMAC-SHA256`):** يُلحق كل قيد كسطر `JSON` قياسي واحد داخل ملف `.jsonl` ويُعاد تحميله عند إنشاء نسخ جديدة، مع ربط `prev_hash` (`GENESIS_HASH`) وقيمة `entry_hash` وتوقيع `HMAC-SHA256` يُفحص بمقارنة ثابتة الزمن (`hmac.compare_digest`).
2. **تدوير المفاتيح في منتصف السجل (`key_id` Rotation) وكشف الاقتطاع:** يدعم `key_ring` التدوير من `k-2026-q1` إلى `k-2026-q2` مع بقاء القيود القديمة والجديدة قابلة للتحقق معاً ورفض أي `key_id` مجهول أو توقيع مزوّر، إضافةً إلى كشف التعديل والحذف واقتطاع الذيل عبر `verify_ledger()` ونقاط الفحص الموقّعة (`LedgerCheckpoint`).
3. **سلسلة مساءلة صريحة وتنقيح متوافق مع `SDAIA / PDPL` قبل التجزئة:** يفرض نموذج `AuditRecord` ثلاثية المساءلة (`acting_human_id -> delegating_agent_id -> tool_name`) على كل سجل، ويطبّق التنقيح الآمن للست عشري (البريد، الجوال السعودي `+9665`/`009665`/`05`، الهوية الوطنية/الإقامة `[12]\d{9}`، الآيبان `SA...`، ومفاتيح `sk-proj-`/`sk-ant-`/`sk-`/`ghp_`/`hf_`) قبل التجزئة والتوقيع والكتابة، مع ربط مهيكَل بأطر `SDAIA / PDPL` و`EU AI Act` (المادتين `12` و`14`) و`NIST AI RMF`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد الحوكمة والتدقيق | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **سلامة السجل والتوقيع** | سجل إلحاقي فقط `.jsonl` مع `SHA-256` + توقيع `HMAC-SHA256` ومقارنة `hmac.compare_digest` + نقطة فحص منفصلة (`WORM`) | توقيع غير متماثل (`Ed25519` داخل `HSM`) عند الحاجة للتحقق العام بواسطة مدقق خارجي دون مشاركة المفتاح | الاعتماد على `SHA-256` وحده دون مفتاح أو حفظ السجل في الذاكرة دون استمرارية |
| **تدوير المفاتيح (`KMS / Key Rotation`)** | تدوير دوري لمعرّف `key_id` (`k-2026-q1 -> k-2026-q2`) مع حفظ المفاتيح القديمة بوضع التحقق فقط داخل `KMS` | تدوير شهري آلي مع مغلفات مفاتيح (`Envelope KMS`) للبيئات المصرفية عالية الكثافة | استبدال المفتاح القديم وحذفه نهائياً فيتعذر التحقق من سجلات الربع السابق |
| **الامتثال وحماية الخصوصية (`PDPL`)** | تنقيح مسبق بحدود آمنة للست عشري (`SDAIA PDPL`) قبل حساب البصمة والتوقيع والكتابة على القرص | ترميز مستعار قابل للانعكاس (`Vault Tokenization`) عندما يشترط المنظّم ربط الهوية عند الاستدعاء القضائي فقط | تخزين الهوية الوطنية أو الآيبان أو مفاتيح `API` نصاً صريحاً داخل سجل غير قابل للتعديل |
| **الإشراف البشري والمساءلة (`EU AI Act` / `NIST`)** | فرض ثلاثية `acting_human_id -> delegating_agent_id -> tool_name` في كل قيد وتوثيق قرارات الإطلاق في مصفوفة متعددة الأطر | ربط السجل مباشرةً بتذاكر الموافقة (`Change Advisory / HITL ID`) للقرارات ذات الأثر المالي | الاكتفاء بحقل عام `actor="agent"` يُخفي الإنسان الذي أطلق أو اعتمد الإجراء |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تحوّل سجل التدقيق الإلحاقي الموقّع عبر `HMAC-SHA256` إلى قاعدة بيانات تشغيلية قابلة للتحديث والحذف لبيانات العملاء النشطة؛ لأن السجل الإلحاقي مصمّم لعدم القابلية للتعديل، وأي تسرب لبيانات شخصية خام داخله يخلق تعارضاً مباشراً مع حق المحو والتصحيح في نظام حماية البيانات الشخصية (`PDPL`). كما لا يكفي حفظ ملف `.jsonl` ونقطة الفحص على نفس الخادم وحدهما في البيئات عالية التنظيم دون نسخ نقطة الفحص دورياً إلى مخزن معزول للقراءة فقط (`WORM` / دلو مستقل).

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    EV["Human -> Agent -> Tool Event<br/>(acting_human_id · delegating_agent_id · tool_name)"] --> RED["1. Hex-Safe PDPL & Secret Redaction<br/>Before Hashing / Signing / Disk Write"]
    RED --> CAN["2. Canonical JSON Payload<br/>seq + prev_hash + attribution + key_id"]
    CAN --> H["3. SHA-256 Chain<br/>entry_hash = SHA256(canonical)"]
    H --> MAC["4. HMAC-SHA256 Signature<br/>hmac_sig = HMAC(key_ring[key_id], canonical || entry_hash)"]
    MAC --> DISK["5. Append-Only JSONL File<br/>+ Detached Signed LedgerCheckpoint"]
    DISK --> VER{"verify_ledger()<br/>Disk Re-Read + compare_digest"}
    VER -- "All Match" --> OK["Verified Chain + Multi-Key Rotation"]
    VER -- "Tamper / Delete / Forgery / Truncation" --> FAIL["Failure Code<br/>HASH / SEQUENCE / HMAC / TAIL_TRUNCATION"]
```

### معادلات الترابط التشفيري والتحقق بمفتاح دوّار (`SHA-256` + `HMAC-SHA256`)

1. **معادلة الترابط التسلسلي (`SHA-256 Hash Chain`):**
   بدءاً من بصمة التأسيس $h_0 = \texttt{"0"}^{64}$، يُحسب لكل قيد $i \ge 1$ التمثيل القياسي $P_i = \text{CanonicalJSON}(\text{seq}_i,\, t_i,\, u_i,\, a_i,\, \tau_i,\, \text{summary}_i^{\text{redacted}},\, \text{kid}_i,\, h_{i-1})$ وتكون بصمته:

$$h_i = \text{SHA256}(P_i)$$

2. **معادلة التوقيع المصادق عليه ومقاومة التزوير (`RFC 2104 HMAC-SHA256`):**
   باستخدام المفتاح النشط $K_{\text{kid}_i}$ من حلقة المفاتيح $\mathcal{K}$، يُحسب التوقيع التشفيري لكل قيد كما يلي:

$$\sigma_i = \text{HMAC-SHA256}\!\left(K_{\text{kid}_i},\; P_i \,\|\, \texttt{"|"} \,\|\, h_i\right)$$

   وعند الفحص عبر `verify_ledger()` يتحقق النظام لكل سطر $i \in \{1,\dots,N\}$ بزمن ثابت (`hmac.compare_digest`) من الشروط الثلاثة معاً، إضافةً إلى مطابقة نقطة الفحص الموقّعة $(N_{\text{cp}},\, h_{\text{cp}},\, \sigma_{\text{cp}})$ لمنع اقتطاع الذيل:

$$\text{Valid}(L,\, \text{cp}) \iff \forall i \in \{1,\dots,N\}:\; \Big(\text{seq}_i = i \;\land\; \text{prev}_i = h_{i-1} \;\land\; h_i = \text{SHA256}(P_i) \;\land\; \sigma_i = \text{HMAC}(K_{\text{kid}_i}, P_i \| h_i)\Big) \;\land\; \Big(N \ge N_{\text{cp}} \;\land\; h_{N_{\text{cp}}} = h_{\text{cp}}\Big)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة عند التدقيق | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. إعادة حساب السلسلة بالكامل بعد الاختراق** | تطابق جميع قيم `SHA-256` رغم تغيير مبلغ الاسترداد | الاعتماد على `SHA-256` دون مفتاح سري منفصل (`HMAC-SHA256`) | توقيع كل قيد بمفتاح `HMAC-SHA256` مخزّن في `KMS` والتحقق عبر `hmac.compare_digest` |
| **2. اقتطاع آخر القيود دون إنذار** | اجتياز فحص `prev_hash` رغم اختفاء آخر `10` قيود | فحص السلسلة داخلياً دون مقارنة برأس موثق خارجي | حفظ `LedgerCheckpoint` موقّع في مخزن معزول وتمريره إلى `verify_ledger(checkpoint=cp)` |
| **3. كسر السجل التاريخي بعد تدوير المفتاح** | فشل جميع قيود الربع السابق فور تبديل مفتاح التوقيع | الاحتفاظ بمفتاح واحد فقط بدلاً من حلقة مفاتيح مفهرسة بمعرّف `key_id` | اعتماد `key_ring: dict[str, bytes]` مع `rotate_key()` وحفظ `key_id` داخل كل قيد |
| **4. إتلاف معرّفات `trace_id` أو تسريب الهوية** | فساد بصمات الست عشري أو ظهور `1055443322` في `.jsonl` | تعبيرات `regex` بلا حدود آمنة أو تطبيق التنقيح بعد الحفظ | تشغيل `redact_pdpl_pii_and_secrets()` بحدود `(?<![A-Za-z0-9_])` قبل التجزئة والكتابة |
| **5. ورقة حوكمة مملوءة مسبقاً بلا قرار فعلي** | اعتماد إطلاق الإنتاج دون تحديد مالك أو معيار قبول حقيقي | نسخ جداول جاهزة دون تقييم مخاطر النظام المستهدف | إلزام الفريق باستكمال جميع خانات `[ ... ]` وقرار الإطلاق في [`worksheet.md`](worksheet.md) |

---

## التطبيق العملي (`worksheet.md` + `examples/`)

ينفّذ [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) دورة تدقيق حية داخل مجلد مؤقت: كتابة سجل `.jsonl` منقّح وفق `PDPL`، وتدوير المفتاح من `k-2026-q1` إلى `k-2026-q2`، وإنشاء نقطة فحص موقّعة، وإعادة التحميل من القرص، ثم محاكاة ثلاثة هجمات حقيقية (التعديل في المنتصف، الحذف من المنتصف، واقتطاع الذيل) للتحقق من انكشاف كل منها بدقة.

```bash
# تشغيل سجل التدقيق الموقّع ومحاكاة التلاعب والحذف واقتطاع الذيل
PYTHONDONTWRITEBYTECODE=1 python3 examples/audit_trail_governor.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_audit_ledger_checkpoint.py
```

### توزيع الوقت المقترح (105 دقيقة)

1. **أطر الحوكمة الثلاثة وسلسلة المساءلة (25 دقيقة):** ربط متطلبات `SDAIA / PDPL` و`EU AI Act` (المادتين `12` و`14`) و`NIST AI RMF` بالضوابط التقنية الفعلية.
2. **فحص سجل `.jsonl` وتوقيع `HMAC-SHA256` وتدوير المفاتيح (35 دقيقة):** تشغيل [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) وتدقيق معادلات الترابط ونقاط الفحص وكشف الاقتطاع.
3. **استكمال دراسة الحالة المفتوحة (25 دقيقة):** تعبئة جميع خانات `[ ... ]` وقرارات المصفوفة وسياسة التدوير وقرار `Go / No-Go` داخل [`worksheet.md`](worksheet.md).
4. **واجب إثبات البناء (20 دقيقة):** إتمام مهام [`assignment.md`](assignment.md) واجتياز جميع `13` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع تنظيمية ومعايير تشفيرية رسمية
- [NIST AI Resource Center (`AIRC`) — AI Risk Management Framework](https://airc.nist.gov/) — الإطار القياسي لإدارة مخاطر الذكاء الاصطناعي (`Govern` و`Map` و`Measure` و`Manage`).
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني الرسمي لحوكمة الذكاء الاصطناعي وحماية البيانات الشخصية في المملكة العربية السعودية.
- [EU Artificial Intelligence Act — Official Portal](https://artificialintelligenceact.eu/) — متطلبات التسجيل التلقائي (`Article 12`) والإشراف البشري (`Article 14`) للأنظمة عالية المخاطر.
- [Python Standard Library — `hmac` Keyed-Hashing for Message Authentication](https://docs.python.org/3/library/hmac.html) — التوثيق الرسمي لتوليد توقيعات `HMAC-SHA256` والمقارنة ثابتة الزمن عبر `hmac.compare_digest`.
- [IETF RFC 2104 — HMAC: Keyed-Hashing for Message Authentication](https://datatracker.ietf.org/doc/html/rfc2104) — المواصفة المعيارية لخوارزمية `HMAC` وخصائصها الأمنية ضد التزوير.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — توثيق سجلات التدقيق وحوكمة قرارات وأدوات الوكلاء المؤسسية.
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — تحليل مخاطر اختراق مسارات الوكلاء وضرورة سجلات التدقيق المقاومة للتلاعب.

[المحطة السابقة: المراقبة والتعامل مع الحوادث](../18-observability-and-incident-handling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: وكلاء البرمجة واستخدام الحاسوب](../19b-coding-and-computer-use-agents/README.md)
