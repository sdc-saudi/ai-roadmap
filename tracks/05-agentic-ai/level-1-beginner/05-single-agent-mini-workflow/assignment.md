# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | سير عمل مصغر لوكيل واحد

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء حلقة `ReAct` ثنائية الوضع فوق `httpx` و`respx` VCR مع عقود `Pydantic v2` صارمة، والتصحيح الذاتي من أخطاء الأدوات، وكاشف دورات ببصمة `SHA-256` معيارية، وقواطع `max_steps` ورموز `tiktoken` والتكلفة بالدولار.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_single_agent_checkpoint.py`](tests/test_single_agent_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مخططات `OpenAI strict: true` و`Anthropic`** | `4 / 4 tools` | تصدير تكراري صالح لجميع الأدوات دون `default` ومع `additionalProperties: false` |
| **حلقة `ReAct` متعددة الخطوات** | `COMPLETED (3 steps)` | تنفيذ `get_order_status` و`lookup_refund_policy` و`calculate_refund_quote` والتحقق من `FinalOpsAnswer` |
| **التصحيح الذاتي لأخطاء الأدوات** | `2 errors recovered` | تعافي النموذج في الدورة الثانية بعد `ORDER_NOT_FOUND` و`VALIDATION_ERROR` (`amount_sar=true`) |
| **كاشف الدورات المعياري (`SHA-256`)** | `CYCLE_DETECTED` | إيقاف التكرار فوراً حتى عند إعادة ترتيب مفاتيح JSON في المعاملات |
| **قواطع الخطوات والرموز والتكلفة** | `3 circuit breakers` | تفعيل `MAX_STEPS_EXCEEDED` و`TOKEN_BUDGET_EXCEEDED` و`COST_BUDGET_EXCEEDED` بأمان |
| **زمن التشغيل دون اتصال** | `< 3s` | اجتياز جميع `12` اختباراً حتمياً عبر شريط VCR دون مفتاح API حي |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تتبع المسارات الخمسة في شريط VCR (10 دقائق)
افحص [`examples/fixtures/recorded_react_trajectories.json`](examples/fixtures/recorded_react_trajectories.json) و[`examples/single_agent_react.py`](examples/single_agent_react.py) وتأكد من:
1. كيف تتطابق بصمة `canonical_tool_signature()` في سيناريو `cycle_detected_loop` رغم تبديل ترتيب `include_audit` و`order_id`؟
2. كيف يمرّر `SingleAgentReActRunner` حمولة `is_error=True` و`hint` في سيناريو `error_recovery_self_correct` ليصحح النموذج الاستدعاءين في الدورة الثانية؟
3. أين تُفحص حدود `max_total_tokens` و`max_cost_usd` لمنع استنزاف الميزانية قبل وبعد كل استدعاء؟

### المهمة 2 — التحقق من فصل الوضعين الحي والحتمي (10 دقائق)
شغّل [`examples/single_agent_react.py`](examples/single_agent_react.py) وراجع:
1. مخرجات `build_runtime_mode_banner()` وحقل `res.mode` في `AgentRunResult`.
2. سجل `ReActStepTrace` الكامل لكل خطوة بما يشمل `signature_sha256` و`turn_input_tokens` و`cumulative_cost_usd`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`register_sla_escalation_tool_challenge`):
1. عرّف عقد `CheckEscalationWindowArgs(BaseModel)` صارماً (`ConfigDict(extra="forbid")`) يحوي `severity: Literal["sev1", "sev2", "sev3"]` و`elapsed_minutes: StrictInt` (مع حارس رفض `bool`).
2. سجّل أداة `check_escalation_window` داخل نسخة جديدة من `OpsToolRegistry` عبر `ToolSpec`.
3. صدّر مخططها بصيغة `OpenAI strict: true` وتحقق من قبول `(severity="sev1", elapsed_minutes=20)` ورفض `elapsed_minutes=True` برمز `VALIDATION_ERROR`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/single_agent_react.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_single_agent_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى المبتدئ

- [ ] تشغيل [`examples/single_agent_react.py`](examples/single_agent_react.py) والتحقق من نجاح المسارات الأربعة الرئيسية.
- [ ] اجتياز جميع اختبارات [`tests/test_single_agent_checkpoint.py`](tests/test_single_agent_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والانتقال إلى [**مشروع المستوى المبتدئ**](../project-single-agent-safe-tool/README.md).

[العودة إلى صفحة المحطة](README.md)
