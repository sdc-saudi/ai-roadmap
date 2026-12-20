[المحطة السابقة: الذاكرة والاسترجاع](../08-memory-and-retrieval/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حالات اختبار الوكلاء](../10-agent-test-cases/README.md)

# المحطة 09 — الموافقات البشرية داخل الحلقة (`Human-in-the-Loop Approvals`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/09-human-in-the-loop-approvals/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **120 دقيقة** (`30 د` اقتصاديات المخاطرة وإرهاق الموافقات + `40 د` بناء `LangGraph interrupt()` و`SQLite` في Colab + `20 د` اختبار `TOCTOU` و`TTL` ومنع إعادة التشغيل + `30 د` واجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [الذاكرة طويلة المدى والاسترجاع الهجين (`08`)](../08-memory-and-retrieval/README.md) · [التخطيط والتنسيق (`06`)](../06-planning-and-orchestration/README.md) |
| **الحزم الفعلية** | `langgraph>=1.0`، `pydantic>=2.9`، `sqlite3` القياسية، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) · [`assignment.md`](assignment.md) · [`tests/test_hitl_checkpoint.py`](tests/test_hitl_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

منح وكيل ذكي صلاحية تنفيذ إجراءات لا رجعة فيها (مثل استرداد مالي كبير أو مراسلة عملاء خارجيين أو حذف جدول إنتاجي) دون بوابة تحقق بشرية صلبة يضع النظام مباشرة تحت خطر **الصلاحية المفرطة (`OWASP LLM: Excessive Agency`)**. في المقابل، تنهار بوابات الموافقة الساذجة المبنية على قواميس في الذاكرة العشوائية بسبب أربعة أعطال أمنية وتشغيلية خطيرة:

1. **ضياع التذاكر المعلّقة عند إعادة التشغيل (`Volatile Memory Loss`):** عندما تنتظر الموافقة البشرية دقائق أو ساعات ثم يُعاد تشغيل الخادم، يختفي قاموس الذاكرة العشوائية بالكامل؛ لذا تُخزَّن تذاكر الموافقة وسجل التدقيق في قاعدة دائمة (`SQLite`) مرتبطة بنقطة حفظ `LangGraph` (`InMemorySaver` للتطوير و`PostgresSaver` في الإنتاج) عبر `interrupt()` و`Command(resume=...)`.
2. **ثغرة التلاعب بالمعاملات بين الموافقة والتنفيذ (`TOCTOU Argument Tampering`):** إذا راجع البشري طلباً لاسترداد `850` ريالاً ثم تغيّرت المعاملات عند الاستئناف إلى `8500` ريال، فإن التنفيذ دون ربط تشفيري يُفقد البوابة معناها؛ الصواب هو **الربط المعياري ببصمة `SHA-256`** (`canonical_action_hash`) وقت إنشاء التذكرة وإعادة التحقق منها قبل التنفيذ وإصدار `TOCTOU_ARGUMENT_MISMATCH` عند أي اختلاف.
3. **إعادة تنفيذ التذكرة نفسها والموافقات المتأخرة (`Replay & Stale Approvals`):** إعادة إرسال Webhook مكرر أو الموافقة على تذكرة متقادمة بعد تغيّر حالة النظام قد يكرر التحويل المالي؛ لذلك نفرض **انتهاء صلاحية بساعة رتيبة (`Monotonic TTL`)** برمز `APPROVAL_EXPIRED` واستهلاكاً أحادي الاستخدام (`CONSUMED`) يرفض أي إعادة محاولة برمز `APPROVAL_ALREADY_CONSUMED`.
4. **إرهاق الموافقات (`Approval Fatigue`):** إيقاف كل عملية قراءة بسيطة أو بريد داخلي يغرق المراجعين فيوافقون تلقائياً دون قراءة؛ لذلك نعتمد **تصنيف مخاطر ديناميكي ثلاثي المستويات (`LOW` / `MEDIUM` / `HIGH`)** وسقفاً أقصى للموافقة الفردية (`max_single_approval_sar`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة بوابة الموافقة | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **محرك الإيقاف والاستئناف** | `LangGraph` `StateGraph` + `interrupt()` و`Command(resume=...)` مع نقطة حفظ (`Checkpointer`) لكل `thread_id` | طابور مهام غير متزامن (`Temporal` أو `Celery`) للعمليات الطويلة جداً الممتدة لأيام | تعليق خيط الخادم (`blocking input()`) بانتظار رد بشري أو محاكاة التوقف بحلقات انتظار |
| **تخزين التذاكر والتدقيق** | مخزن علائقي دائم (`SQLite` محلياً أو `PostgreSQL` في الإنتاج) مع قيد `PRIMARY KEY` وسجل `audit_log` للإلحاق فقط | خدمة موافقات مؤسسية (`ServiceNow` / `Jira Approvals`) مرتبطة عبر Webhook موقّع | حفظ التذاكر المعلّقة في `dict` داخل الذاكرة العشوائية |
| **سلامة المعاملات (`TOCTOU`)** | بصمة `SHA-256` معيارية (`sort_keys=True`) على `(action_name, arguments)` تُتحقق منها قبل استدعاء الأداة | توقيع `HMAC-SHA256` بمفتاح خادم عند عبور التذكرة لشبكة خارجية أو متصفح المراجع | تمرير المعاملات من استجابة المراجع مباشرة دون مقارنة بالبصمة الأصلية |
| **انتهاء الصلاحية (`TTL`) ومنع الإعادة** | ساعة رتيبة (`time.monotonic` قابلة للحقن في الاختبارات) + تحويل الحالة ذرياً إلى `CONSUMED` بعد التنفيذ | توقيت قاعدة البيانات الموحد مع مفتاح عدم التكرار (`Idempotency-Key`) في الأنظمة متعددة العقد | استخدام `datetime.now()` وحده لحساب المهلة أو السماح بإعادة تنفيذ تذكرة `APPROVED` |
| **سياسة تصنيف المخاطر** | مصنّف ديناميكي حسب الأداة والأثر (بريد `@sdc.sa` الداخلي `LOW` مقابل الخارجي `MEDIUM`، وشرائح الاسترداد، وسقف `max_single_approval_sar`) | محرك سياسات منفصل (`OPA` / `Cedar`) عند تعدد الفرق والقواعد التنظيمية | قواعد ثابتة باسم الأداة فقط أو طلب موافقة بشرية على كل استدعاء قراءة |

> **متى لا تستخدم بوابة الموافقة البشرية؟ (`When NOT to Use`)**
> لا تضع بوابة موافقة بشرية على عمليات القراءة فقط (`Read-Only`) مثل `get_account_balance` أو الاستعلامات الداخلية أو الإجراءات منخفضة الأثر القابلة للتراجع الفوري مثل إشعارات البريد الداخلي لنطاق `@sdc.sa` أو الاستردادات الصغيرة دون `100 SAR`. الإفراط في استدعاء البشر يصنع **إرهاق الموافقات (`Approval Fatigue`)** حيث ينخفض انتباه المراجع ويصبح النقر على «موافق» آلياً بلا فحص، وهو ما يضعف الأمان بدلاً من تقويته.

---

## سياسة تصنيف المخاطر والحدود التشغيلية

| مستوى الخطورة | الأداة والشرط الديناميكي | سلوك البوابة (`DurableHITLGate`) |
| :--- | :--- | :--- |
| **`LOW`** | `get_account_balance` أو `send_status_email` إلى نطاق `@sdc.sa` أو `issue_refund` بمبلغ `< 100 SAR` | تنفيذ تلقائي فوري (`AUTO_EXECUTED`) مع تسجيل حدث في `audit_log` دون مقاطعة بشرية |
| **`MEDIUM`** | `send_status_email` إلى نطاق خارجي أو `issue_refund` بمبلغ `100 <= amount_sar < 5000` | إيقاف عبر `LangGraph interrupt()` بانتظار تأكيد مشغّل والتحقق من بصمة `SHA-256` و`TTL` |
| **`HIGH`** | `issue_refund` بمبلغ `>= 5000 SAR` (حتى سقف `max_single_approval_sar`) أو `delete_production_table` أو أي أداة غير مسجلة | إيقاف إلزامي (`Fail-Closed`) يتطلب مراجعاً أعلى وتبريراً موثقاً (`RATIONALE_REQUIRED` عند خلوّه) |
| **محجوب تلقائياً** | استرداد يتجاوز `max_single_approval_sar` (الافتراضي `25,000 SAR`) أو أداة غير معروفة | حجب فوري قبل إنشاء التذكرة (`APPROVAL_CEILING_EXCEEDED` أو `UNKNOWN_TOOL`) وإحالة للتحكم المزدوج |

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
stateDiagram-v2
    [*] --> RiskCheck: ActionRequest Submitted
    RiskCheck --> AUTO_EXECUTED: Risk == LOW
    RiskCheck --> BLOCKED: Unknown Tool / Exceeds Ceiling
    RiskCheck --> PENDING: Risk in {MEDIUM, HIGH} + Persist SHA-256 + LangGraph interrupt()
    PENDING --> EXPIRED: Monotonic Elapsed > TTL
    PENDING --> REJECTED: Command(resume approved=False)
    PENDING --> PENDING: HIGH Risk & Empty Rationale (RATIONALE_REQUIRED)
    PENDING --> TOCTOU_BLOCKED: SHA-256 Mismatch on Resume
    PENDING --> APPROVED: Approved & SHA-256 Verified
    APPROVED --> CONSUMED: Execute Tool Atomically + Audit Log
    CONSUMED --> BLOCKED: Single-Use Replay Attempt (APPROVAL_ALREADY_CONSUMED)
    REJECTED --> BLOCKED: Re-Resolution Attempt (APPROVAL_ALREADY_RESOLVED)
    EXPIRED --> [*]
    TOCTOU_BLOCKED --> [*]
    AUTO_EXECUTED --> [*]
```

### 1. معيار القيمة المتوقعة لتحديد عتبة الموافقة البشرية

لا ينبغي تصعيد أي إجراء للمراجعة البشرية إلا إذا تجاوزت **الخسارة المتوقعة** عند خطأ الوكيل تكلفة وقت المراجعة وتأخير العميل:

$$E[L] = p_{\text{err}} \cdot C_{\text{impact}} > C_{\text{review}}$$

فإذا كان احتمال خطأ الوكيل $p_{\text{err}} = 0.02$ وتكلفة المراجعة البشرية $C_{\text{review}} = 2\;\text{SAR}$، فإن العتبة الاقتصادية لتعليق الاسترداد تقع عند:

$$C_{\text{impact}}^* = \frac{C_{\text{review}}}{p_{\text{err}}} = \frac{2}{0.02} = 100\;\text{SAR}$$

وهذا يبرّر هندسياً تنفيذ الاستردادات الأقل من `100 SAR` تلقائياً وتعليق ما فوقها للمراجعة.

### 2. حد استقرار طابور المراجعة ومكافحة إرهاق الموافقات (`SLA Bound`)

إذا وصلت طلبات الموافقة بمعدل $\lambda_{\text{HITL}}$ طلباً في الساعة وكانت قدرة فريق المراجعة $\mu_{\text{rev}}$ طلباً في الساعة، فإن معامل الإشغال $\rho$ وزمن الانتظار التقريبي في طابور `M/M/1` يخضعان للعلاقة:

$$\rho = \frac{\lambda_{\text{HITL}}}{\mu_{\text{rev}}} < 1, \qquad W_q = \frac{\rho}{\mu_{\text{rev}}(1 - \rho)}$$

عندما يدفع تصميم سيئ الإجراءات منخفضة المخاطر إلى البوابة فيقترب $\rho \to 1$، ينفجر زمن الانتظار $W_q$ وتنتهي مهلة التذاكر (`APPROVAL_EXPIRED`) ويظهر إرهاق الموافقات.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تلاعب بالمعاملات بعد الموافقة (`TOCTOU`)** | تنفيذ مبلغ `8500 SAR` رغم موافقة المراجع على `850 SAR` | الاعتماد على المعاملات المرسلة لحظة الاستئناف دون ربط تشفيري | حساب `canonical_action_hash()` عبر `SHA-256` وقت التوقف ومطابقته قبل التنفيذ مع حجب `TOCTOU_ARGUMENT_MISMATCH` |
| **2. تنفيذ مزدوج بسبب إعادة إرسال Webhook** | خصم الاسترداد نفسه مرتين للمعرف `HITL-...` | بقاء التذكرة قابلة لإعادة الاستدعاء أو غياب حالة `CONSUMED` الدائمة | تحويل الحالة ذرياً إلى `CONSUMED` في `SQLite` ورفض أي تكرار برمز `APPROVAL_ALREADY_CONSUMED` |
| **3. تنفيذ قرار متأخر بعد تغيّر حالة الحساب** | موافقة بشرية تصل بعد ساعتين وتنفّذ إجراءً لم يعد صالحاً | غياب انتهاء الصلاحية (`TTL`) أو الاعتماد على ساعة النظام القابلة للقفز | فحص الفارق الرتيب `clock() - created_mono > ttl_seconds` وتحويل التذكرة إلى `EXPIRED` |
| **4. ضياع حالة الموافقات بعد إعادة النشر** | عودة `Unknown approval_id` أو السماح بإعادة استخدام تذكرة قديمة بعد Restart | حفظ التذاكر وسجل التدقيق في قاموس ذاكرة عشوائية فقط | تخزين التذاكر وسجل التدقيق في `SQLite`/`PostgreSQL` وإعادة تحميلها عند إقلاع `DurableHITLGate` |
| **5. موافقة شكلية بلا مبرر على إجراء حرج** | تنفيذ استرداد `>= 5000 SAR` أو حذف جدول دون سبب موثق للمدقق | قبول `rationale=""` للإجراءات عالية الخطورة | فرض تبرير غير فارغ لكل إجراء `HIGH` وإرجاع `RATIONALE_REQUIRED` مع إبقاء التذكرة `PENDING` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) بوابة `DurableHITLGate` المتكاملة مع `LangGraph StateGraph` و`InMemorySaver` و`interrupt()` / `Command(resume=...)` محلياً وبشكل حتمي كامل دون الحاجة لمفاتيح API.

```bash
# تشغيل مسار LangGraph interrupt/resume واختبارات TOCTOU وTTL والاستمرارية
PYTHONDONTWRITEBYTECODE=1 python3 examples/hitl_approval_gate.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_hitl_checkpoint.py
```

### توزيع الوقت المقترح (120 دقيقة)

1. **القراءة والقرارات المعمارية (30 دقيقة):** فهم نموذج الخسارة المتوقعة $E[L]$، ومكافحة إرهاق الموافقات، وآلة حالات البوابة مع `TOCTOU_BLOCKED` و`CONSUMED`.
2. **التطبيق التفاعلي في Colab (40 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لتجربة `LangGraph interrupt()` و`Command(resume=...)` ومقارنة البريد الداخلي `@sdc.sa` مقابل الخارجي وشرائح الاسترداد.
3. **اختبار الهجمات والاستمرارية (20 دقيقة):** كسر بصمة `SHA-256` لمحاكاة `TOCTOU`، وتقديم الساعة الرتيبة لاختبار `APPROVAL_EXPIRED`، وإعادة فتح قاعدة `SQLite` للتحقق من بقاء منع الإعادة.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [LangGraph — Human-in-the-Loop Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) — التوثيق الرسمي لدالة `interrupt()` والاستئناف عبر `Command(resume=...)`.
- [LangGraph — Persistence & Checkpointers](https://docs.langchain.com/oss/python/langgraph/persistence) — حفظ حالة الخيوط (`thread_id`) واستعادتها بين التوقف والاستئناف.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — متى وكيف نضع نقاط مراجعة بشرية دون تعطيل فائدة الوكيل.
- [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — معالجة خطر الصلاحية المفرطة (`Excessive Agency`) في الوكلاء.
- [Python `sqlite3` Durable State Documentation](https://docs.python.org/3/library/sqlite3.html) — الحفظ الدائم لتذاكر الموافقة وسجل التدقيق.
- [Pydantic v2 — Strict Validation Models](https://pydantic.dev/docs/validation/latest/get-started/) — التحقق الصارم من عقود الطلبات والتذاكر والقرارات.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — بناء رسوم الحالة ونقاط التوقف البشرية واستئناف التنفيذ في `LangGraph`.
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — لماذا تشكل بوابات الرقابة البشرية صمام الأمان الأساسي ضد أخطاء الوكلاء.

[المحطة السابقة: الذاكرة والاسترجاع](../08-memory-and-retrieval/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حالات اختبار الوكلاء](../10-agent-test-cases/README.md)
