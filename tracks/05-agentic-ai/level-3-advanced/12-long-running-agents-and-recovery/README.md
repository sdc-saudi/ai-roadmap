[المحطة السابقة: تنسيق الوكلاء المتعددين](../11-multi-agent-coordination/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقييم وتتبع مسارات الوكلاء](../13-agent-evaluation-and-tracing/README.md)

# المحطة 12 — الوكلاء طويلو التشغيل والتعافي من الأخطاء (`Long-Running Agents and Recovery`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/12-long-running-agents-and-recovery/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` هندسة التنفيذ المتين ورموز التسييج وصندوق الصادر المعاملاتي + `50 د` بناء محرّك `SQLite WAL` مع `Lease/Heartbeat` و`fencing_token` + `35 د` محاكاة الانهيار النصفي وإعادة التشغيل الانتقائي في Colab + `30 د` واجب `assignment.md` وبوابة `pytest`) |
| **المتطلبات السابقة** | [تنسيق الوكلاء المتعددين (`11`)](../11-multi-agent-coordination/README.md) · [الموافقات البشرية داخل الحلقة (`09`)](../../level-2-intermediate/09-human-in-the-loop-approvals/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `sqlite3` (مدمجة في Python مع `WAL`)، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) · [`assignment.md`](assignment.md) · [`tests/test_durable_recovery_checkpoint.py`](tests/test_durable_recovery_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

الوكلاء طويلو التشغيل الذين ينفّذون مهام متعددة الخطوات (جمع فواتير، احتساب ضريبة القيمة المضافة، إرسال أمر تسوية مالية، ثم نشر تقرير تدقيق) معرّضون حتماً لانقطاع الشبكة، أو إعادة تشغيل الحاوية (`Pod Eviction`)، أو تعليق عامل حي لفترة أطول من مهلة المراقبة. الاحتفاظ بالحالة في الذاكرة (`RAM`) أو في قاعدة `:memory:` يعني ضياع التقدم كله عند أول عطل، والأسوأ منه هو **الانهيار النصفي (`Mid-Step Crash`)**: أن يُرسل العامل طلباً خارجياً حقيقياً (مثل خصم `1150 SAR`) ثم ينهار **قبل** حفظ نقطة التحقق للخطوة نفسها، فيعيد العامل البديل تشغيل الخطوة ويدفع المبلغ مرتين!

الحل الإنتاجي الموثوق يقوم على أربع ركائز هندسية متكاملة داخل محرك التنفيذ المتين (`DurableExecutionEngine`) المبني على **`SQLite WAL` مدعوم بملف حقيقي على القرص**:

1. **التخزين المتين بوضع `SQLite WAL` وبصمات السلامة (`Step-Level Checkpoints`):** فتح ملف قاعدة بيانات حقيقي بإعدادات الإنتاج (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;`) ومعاملات `BEGIN IMMEDIATE` لحفظ كل خطوة ذرياً مع `(run_id, step_index, step_key)` وبصمة `SHA-256` للتحقق من سلامة الحمولة عند الاستئناف.
2. **عقود الإيجار ونبضات الحياة ورمز التسييج المتزايد (`Lease + Heartbeat + Monotonic Fencing Token`):** لا يُسمح لعاملين بتشغيل المهمة نفسها في آنٍ واحد. يكتسب العامل النشط عقد إيجار محدود المدة (`lease_ttl_seconds`) يجدده عبر `renew_heartbeat()`. عند انقضاء `lease_expires_at` (محسوبة عبر ساعة حقنية حتمية `clock: Callable[[], float] = time.monotonic` دون أي `time.sleep`)، يستحوذ العامل البديل على العقد مع رفع `fencing_token` بمقدار `+1`، وتُرفض أي كتابة متأخرة من العامل الزومبي القديم فوراً بخطأ `StaleFencingTokenError`.
3. **جدول الصادر المعاملاتي ومفاتيح عدم التكرار (`Transactional Outbox / Idempotency-Key Table`):** قبل استدعاء أي خدمة خارجية ذات أثر جانبي، يُسجّل الأثر في جدول `outbox_effects` بمفتاح عدم تكرار حتمي (`idempotency_key`). عند انهيار العامل أ بعد تنفيذ التحويل المالي وقبل حفظ نقطة تحقق الخطوة، يفتح العامل ب (نسخة محرك جديدة تماماً) ملف SQLite نفسه، فيجد الأثر بحالة `DISPATCHED` ويعيد استخدام الإيصال المخزّن ليبقى عدّاد التنفيذ الخارجي **`external_dispatch_count == 1`** بالضبط.
4. **إعادة التشغيل الانتقائي (`Selective Replay — replay_from_step`):** حذف نقاط التحقق من خطوة محددة وما يليها فقط (`step_index >= target_index`) عند تعديل منطق حسابي لاحق، مع الحفاظ على الخطوات السابقة ومفاتيح `outbox_effects` المرسلة مسبقاً حتى لا تتكرر الآثار الخارجية.

### التوصية الإنتاجية الافتراضية (أواخر 2026): `LangGraph Persistence` مقابل `Temporal` مقابل `DBOS`

| المنصة / الخيار | متى تكون التوصية الافتراضية (أواخر 2026)؟ | آلية التخزين والاستئناف | أبرز المفاضلات والقيود |
| :--- | :--- | :--- | :--- |
| **`SQLite WAL` + `Outbox` (نموذج هذه المحطة)** | خدمات الوكلاء أحادية العقدة، والأدوات المحلية، والاختبارات الحتمية، والنماذج الإنتاجية الأولى منخفضة الكلفة | ملف محلي `WAL` + `runs` + `step_checkpoints` + `outbox_effects` + `fencing_token` | كتابة متزامنة على عقدة واحدة؛ للانتقال متعدد العقد نرحّل الجداول نفسها إلى `PostgreSQL` |
| **`LangGraph Persistence` (`PostgresSaver` / `SqliteSaver`)** | وكلاء `LangGraph` التفاعليون الذين يحتاجون موافقات بشرية (`interrupt`)، وسفراً زمنياً (`time-travel`)، وذاكرة خيط محادثة | لقطات حالة (`Checkpointer`) بعد كل `Super-step` في `SQLite` أو `PostgreSQL` | ممتاز لتدفقات `LangGraph`، لكنه يتطلب تصميم `Outbox`/مفاتيح عدم تكرار صريحة للآثار الخارجية |
| **`Temporal`** | مهام مؤسسية موزّعة تمتد لساعات أو أسابيع عبر عشرات الخدمات المصغّرة بموثوقية عالية وإعادة تشغيل حتمية كاملة | خادم `Temporal Server` + سجل أحداث (`Event History`) و`Activities` مع `Heartbeats` وإعادة محاولة | أعلى ضمان موثوقية للمهام الطويلة، لكنه يضيف عبء تشغيل بنية `Temporal` (أو خدمة مدارة) |
| **`DBOS`** | فرق `Python/TypeScript` التي تريد تنفيذاً متيناً خفيفاً فوق `PostgreSQL` دون تشغيل خادم تنسيق منفصل | مكتبة خفيفة تسجّل الخطوات و`Workflows` مباشرةً داخل جداول `PostgreSQL` القائمة | أبسط تشغيلياً من `Temporal` ومناسب جداً لفرق تعتمد `PostgreSQL`، لكنه أقل نضجاً في تعدد اللغات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُثقل طلبات الويب السريعة (`< 2s`) أو عمليات القراءة الخالصة عديمة الأثر الجانبي بعقود إيجار وجداول صادر ونبضات حياة؛ فإعادة محاولة HTTP بسيطة مع مهلة واضحة تكفي وأسرع بكثير. كما لا تستخدم ملف `SQLite WAL` على نظام ملفات شبكي مشترك (`NFS`/`EFS`) لعدة حاويات متنافسة في الإنتاج؛ فعند تعدد العقد يجب الانتقال إلى `PostgreSQL` أو `DBOS` أو `Temporal`.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    WA["Worker A<br/>(fencing_token = 1)"] --> S1["Step 0: fetch_invoices<br/>+ Step 1: compute_vat"]
    S1 --> OUT["Step 2: settle_payment<br/>outbox_effects = DISPATCHED (1x)"]
    OUT --> CRASH["Crash BEFORE step_checkpoints!"]
    CRASH -. "Fake Clock advances > lease_expires_at" .-> WB["New Engine / Worker B<br/>(fencing_token = 2)"]
    WB --> SKIP["Skip Steps 0 & 1<br/>(SHA-256 verified)"]
    SKIP --> REUSE["Re-enter Step 2 -> Reuse outbox<br/>(external_dispatch_count == 1)"]
    REUSE --> S3["Step 3: publish_audit_summary<br/>COMPLETED"]
    WA -. "Zombie write (token=1 < 2)" .-> REJ["REJECTED<br/>(StaleFencingTokenError)"]
```

### المعادلات الحاكمة للتعافي وعقود الإيجار

1. **نسبة العمل المُنقَذ بفضل نقاط الحفظ (`Checkpoint Savings Ratio`):** إذا تألف سير العمل من $N$ خطوات متساوية التكلفة ووقع الانهيار عند الخطوة $(k + 1)$ بعد حفظ $k$ خطوة:

$$S_{\text{ckpt}} = \frac{k}{N}$$

ففي سير عمل من `4` خطوات ينهار في الخطوة الثالثة ($k = 2$)، نُنقذ $S_{\text{ckpt}} = 2 / 4 = 50\%$ من الكلفة، ويرتفع التوفير إلى `80%` عند انهيار الخطوة الخامسة في سير عمل من `5` خطوات.

2. **الحد الأقصى لزمن الاستحواذ بعد تعطل العامل (`Worst-Case Failover Takeover Latency`):**

$$T_{\text{takeover}}^{\max} = \text{TTL}_{\text{lease}} + \Delta_{\text{poll}}$$

حيث $\text{TTL}_{\text{lease}}$ مدة عقد الإيجار و$\Delta_{\text{poll}}$ فترة استطلاع العامل الاحتياطي. تقصير $\text{TTL}_{\text{lease}}$ يسرّع التعافي، لكنه يتطلب تجديد نبضة الحياة بانتظام ($\Delta_{\text{hb}} \le \text{TTL}_{\text{lease}} / 3$) لتجنب الاستحواذ الخاطئ أثناء خطوة طويلة.

3. **شرط الأمان الصارم لرمز التسييج المتزايد (`Monotonic Fencing Safety Invariant`):** كل استحواذ جديد على الإيجار يرفع الرمز $\tau_{\text{active}} \leftarrow \tau_{\text{prev}} + 1$، ولا تُقبل أي كتابة (`heartbeat`، `step_checkpoint`، أو `outbox_effect`) إلا إذا طابق الرمز المرسل الرمز النشط داخل معاملة `BEGIN IMMEDIATE`:

$$\tau_{\text{write}} = \tau_{\text{active}} \iff \text{Commit Permitted}, \qquad \tau_{\text{zombie}} < \tau_{\text{active}} \implies \text{StaleFencingTokenError}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التشغيل | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. الازدواج المالي بعد انهيار نصفي (`Double Charge`)** | خصم المبلغ مرتين (`dispatch_count == 2`) بعد إعادة التشغيل | تنفيذ الطلب الخارجي دون جدول صادر معاملاتي قبل حفظ نقطة التحقق | تسجيل الأثر في `outbox_effects` بمفتاح `idempotency_key` حتمي وإعادة استخدام الإيصال عند الاستئناف |
| **2. فساد الحالة من عامل زومبي (`Split-Brain Write`)** | عامل قديم مستيقظ يكتب فوق مخرجات العامل البديل | الاعتماد على التحقق من الإيجار وقت البداية فقط دون `fencing_token` عند كل كتابة | فحص `(lease_owner, fencing_token)` ذرياً داخل `BEGIN IMMEDIATE` ورفض أي رمز قديم بخطأ `StaleFencingTokenError` |
| **3. ضياع الحالة عند إعادة تشغيل العملية** | إعادة تنفيذ جميع الخطوات من الصفر بعد إعادة التشغيل | استخدام `sqlite3.connect(":memory:")` أو متغيرات ذاكرة محلية | فرض مسار ملف حقيقي مع `PRAGMA journal_mode=WAL` و`synchronous=NORMAL` و`busy_timeout=5000` |
| **4. تلف صامت في حمولات نقاط الحفظ** | خطوة لاحقة تنهار بأرقام مشوّهة أو مفاتيح ناقصة عند الاستئناف | قراءة `output_json` مباشرةً دون التحقق من بصمة التكامل | حفظ `payload_sha256` مع كل خطوة والتحقق منه في `_load_verified_checkpoints()` ورفع `CheckpointIntegrityError` |
| **5. تكرار الآثار الخارجية عند `Replay` الانتقائي** | إعادة إرسال بريد أو فاتورة عند تشغيل `replay_from_step()` | حذف جدول `outbox_effects` مع حذف `step_checkpoints` | حذف `step_checkpoints` من `step_index >= target_index` فقط مع إبقاء `outbox_effects` سليمة |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) دورة كاملة على ملف `SQLite WAL` حقيقي تشمل: الانهيار النصفي بعد تنفيذ أثر الصادر، ومنع العامل المكرر أثناء سريان الإيجار، والاستحواذ الحتمي بعد تقدم الساعة الحقنية (`FakeClock`)، ورفض كتابة العامل الزومبي (`StaleFencingTokenError`)، وإعادة التشغيل الانتقائي (`replay_from_step`) مع بقاء `external_dispatch_count == 1`.

```bash
# تشغيل محاكاة التعافي الكاملة على ملف SQLite WAL حقيقي
PYTHONDONTWRITEBYTECODE=1 python3 examples/durable_checkpoint_runner.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً دون أي time.sleep)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_durable_recovery_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **مفاهيم التنفيذ المتين والمقارنة المعمارية (35 دقيقة):** استيعاب الفرق بين `SQLite WAL + Outbox` و`LangGraph Persistence` و`Temporal` و`DBOS` ومعادلات $S_{\text{ckpt}}$ و$T_{\text{takeover}}^{\max}$.
2. **تشريح جداول SQLite وعقود التسييج (50 دقيقة):** مراجعة `runs` و`step_checkpoints` و`outbox_effects` وكيفية حماية المعاملات عبر `BEGIN IMMEDIATE`.
3. **التجارب التفاعلية في Colab (35 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لمراقبة الانهيار النصفي واستئناف نسخة محرك جديدة والتحقق من بصمات `SHA-256`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال خلية `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [SQLite Official Docs — Write-Ahead Logging (WAL)](https://www.sqlite.org/wal.html) — الشرح الرسمي لآلية `WAL` ومزايا التزامن والمتانة وضبط `synchronous=NORMAL`.
- [Python Official Docs — sqlite3 Module](https://docs.python.org/3/library/sqlite3.html) — إدارة الاتصالات والمعاملات الصريحة في مكتبة `sqlite3` القياسية.
- [LangGraph Docs — Persistence & Checkpointing](https://docs.langchain.com/oss/python/langgraph/persistence) — توثيق حفظ نقاط التقدم واستئناف الخيوط والسفر الزمني في `LangGraph`.
- [Temporal Docs — Durable Execution & Workflows](https://docs.temporal.io/workflows) — المرجع الصناعي لهندسة التنفيذ المتين الموزع وسجلات الأحداث ونبضات الحياة.
- [DBOS Documentation — Lightweight Durable Execution](https://docs.dbos.dev/) — تنفيذ سير العمل المتين مباشرةً فوق قواعد البيانات العلائقية.
- [Microservices.io — Transactional Outbox Pattern](https://microservices.io/patterns/data/transactional-outbox.html) — نمط صندوق الصادر المعاملاتي لمنع ضياع أو ازدواج الآثار الجانبية الخارجية.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — حفظ نقاط الاستعادة واستئناف سير عمل الوكلاء عند الانقطاع.
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — تصميم خدمات وأدوات وكلاء مستقرة تتعامل مع الأعطال وإعادة المحاولة بأمان.

[المحطة السابقة: تنسيق الوكلاء المتعددين](../11-multi-agent-coordination/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقييم وتتبع مسارات الوكلاء](../13-agent-evaluation-and-tracing/README.md)
