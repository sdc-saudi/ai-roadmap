# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | منتج وكيل ذكي متكامل (`End-to-End Agent Product`)

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المحترف (`Professional`) · **الصيغة:** دفتر Colab + خدمة `FastAPI` و`FastMCP` (`colab_notebook`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق الآلي من خدمة عمليات ثنائية اللغة فوق `FastAPI` تتصل بخادم `FastMCP` حقيقي عبر `stdio`، وتفرض بوابة موافقات `SQLite WAL` محمية ضد `TOCTOU`، وحاكم ميزانية `tiktoken`، وتتبع `OpenTelemetry` منقّح وفق `PDPL`، وسجل تدقيق موقّع بخوارزمية `HMAC-SHA256` مع اجتياز `12` اختباراً حتمياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_e2e_product_checkpoint.py`](tests/test_e2e_product_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **خادم `FastMCP` حقيقي عبر `stdio`** | اكتشاف أدوات + `ToolAnnotations` + مورد | التحقق من `get_order_status` (`readOnlyHint=True`) و`issue_customer_refund` (`destructiveHint=True`) ومعاملات مسطّحة ومورد `ops://policies/refunds` |
| **مسار `FastAPI ASGI` القرائي والتتبع** | `HTTP 200` + شجرة `OTel` بلا بيانات شخصية | تشغيل `/v1/agent/run` برسالة تحوي هوية وجوالاً وآيبان ومفتاح `sk-proj-` مع التحقق من تنقيح جميع النطاقات |
| **بوابة `SQLite WAL HITL` و`TOCTOU` و`TTL`** | تعليق + اعتماد + صد `409` و`410` | صمود التذكرة بعد إعادة فتح القاعدة، صد تعديل المبلغ (`HITL_TOCTOU_MISMATCH`)، وانتهاء المهلة عبر `DeterministicClock` |
| **حاكم ميزانية `tiktoken` (`o200k_base`)** | فتح قاطع `BUDGET_CIRCUIT_OPEN` | احتساب الرموز المخبّأة ورموز الاستدلال وحظر الطلب عند تجاوز سقف التكلفة |
| **سجل التدقيق الموقّع بخوارزمية `HMAC-SHA256`** | `verify() == True` وكشف `HASH_MISMATCH` | توثيق ثلاثية `acting_human_id -> delegating_agent_id -> tool_name` وكشف أي تعديل على ملف `.jsonl` |
| **عقد `OpenAI strict: true` والوضع الثنائي** | `0` مفاتيح `default` + رفض `LIVE_API` بلا مفتاح | التحقق التكراري من `AgentPlan` ومن فشل `LIVE_API` برسالة واضحة عند غياب `OPENAI_API_KEY` |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — تشغيل الخدمة المتكاملة والتحقق من نقل `FastMCP stdio` (12 دقيقة)
شغّل [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) وافحص:
1. قائمة الأدوات المكتشفة من خادم `FastMCP` الفرعي ووسوم `destructiveHint`.
2. الفرق بين التنفيذ الفوري لأداة `get_order_status` وتعليق أداة `issue_customer_refund` في `SQLite WAL`.

### المهمة 2 — تدقيق صد `TOCTOU` وتنقيح `OpenTelemetry` (13 دقيقة)
تتبّع مسار الموافقة والتتبع في [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py):
1. كيف يمنع `canonical_args_digest()` و`hmac.compare_digest()` تمرير مبلغ مختلف عند استدعاء `/v1/approvals/{id}/decision`؟
2. كيف يحافظ `redact_pii_and_secrets()` على بصمة `SHA-256` ذات `64` خانة ست عشرية سليمة بينما يحجب الهوية الوطنية والآيبان ومفاتيح `sk-proj-`/`sk-ant-`/`ghp_`/`hf_`؟

### المهمة 3 — تحدي المتعلّم في الدفتر التفاعلي (`# TODO` — 15 دقيقة)
أكمل الدالة `e2e_rejection_and_tamper_challenge()` داخل [`notebook.ipynb`](notebook.ipynb) لتنفيذ السيناريو التالي:
1. إنشاء خدمة عبر `create_app()` داخل `TemporaryDirectory` مع `DeterministicClock`.
2. إرسال طلب استرداد (`refund_order_en`)، ثم رفضه عبر `POST /v1/approvals/{id}/decision` بقرار `REJECT`.
3. التحقق من أن `audit.verify()` يعيد `(True, None, 2)`، ثم تعديل سطر واحد في `audit_ledger.jsonl` والتحقق من أن `audit.verify()` يكشف التلاعب برمز `HASH_MISMATCH`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/end_to_end_agent_product.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_e2e_product_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى المحترف

- [ ] تشغيل خادم `FastMCP` فعلياً عبر `stdio` دون تلويث `stdout` والتأكد من `ToolAnnotations`.
- [ ] التحقق من صمود موافقات `SQLite WAL` وصد `TOCTOU` وانتهاء `TTL` وفتح قاطع `tiktoken`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) وإتمام تحدي `# TODO` واجتياز `12/12` اختباراً في [`tests/test_e2e_product_checkpoint.py`](tests/test_e2e_product_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
