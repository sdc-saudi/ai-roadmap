[المحطة السابقة: إدارة الحالة والسياق](../04-state-and-context-management/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-single-agent-safe-tool/README.md) · [المحطة التالية: التخطيط والتنسيق](../../level-2-intermediate/06-planning-and-orchestration/README.md)

# المحطة 05 — سير عمل مصغر لوكيل واحد (`Single-Agent ReAct Workflow`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/05-single-agent-mini-workflow/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` مفاهيم حلقة ReAct وقواطع الأمان + `45 د` بناء وتجربة Colab + `30 د` اختبار التصحيح الذاتي وكاشف الدورات وقواطع التكلفة + `30 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | [إدارة الحالة والسياق (`04-state-and-context-management`)](../04-state-and-context-management/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `tiktoken>=0.8`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/single_agent_react.py`](examples/single_agent_react.py) · [`examples/fixtures/recorded_react_trajectories.json`](examples/fixtures/recorded_react_trajectories.json) · [`assignment.md`](assignment.md) · [`tests/test_single_agent_checkpoint.py`](tests/test_single_agent_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

توحّد هذه المحطة لبنات المستوى المبتدئ في **حلقة وكيل واحد حقيقية (`Plan -> Tool Call -> Observation -> Next Step`)** تعمل فوق واجهة نموذج لغوي ثنائية الوضع (`httpx` نحو `OpenAI Responses API` في الوضع الحي، وشريط `respx` VCR متعدد الدورات في الاختبارات). في الإنتاج تفشل حلقات `ReAct` الساذجة بسبب أربعة أعطال قاتلة:

1. **الاستدعاء الدائري الصامت (`Silent Duplicate-Call Loops`):** عندما يرجع النموذج لاستدعاء الأداة نفسها بالمعاملات نفسها بترتيب مفاتيح JSON مختلف (`{"order_id": "ORD-778", "include_audit": false}` مقابل `{"include_audit": false, "order_id": "ORD-778"}`) دون كاشف بصمة معيارية (`SHA-256`)، تستنزف الحلقة الميزانية بلا تقدم.
2. **كسر الجلسة عند أول خطأ أداة بدلاً من التصحيح الذاتي:** إذا أخطأ النموذج في معرّف طلب (`ORD-999`) أو مرّر قيمة `bool` مكان عدد صحيح (`amount_sar=true`)، فإن إسقاط الحلقة يضيّع الجلسة، بينما تغذية `ToolExecutionResult(is_error=True, error_code=..., hint=...)` إلى النموذج تسمح له بالتعافي في الدورة التالية.
3. **غياب قواطع الدائرة للخطوات والرموز والتكلفة:** الاكتفاء بحارس `max_steps` وحده لا يحمي الميزانية إذا استدعى النموذج عدة أدوات متوازية ضخمة في كل دورة؛ لا بد من الجمع بين **`max_steps`** و**قاطع رموز `tiktoken`** و**قاطع كلفة بالدولار (`max_cost_usd`)**.
4. **مخرجات نهائية نصية حرة غير قابلة للتحقق:** إنهاء الحلقة بنص عشوائي يمنع الأنظمة اللاحقة من قراءة القرار؛ لذا يُلزم الوكيل بإرجاع عقد `Pydantic v2` نهائي (`FinalOpsAnswer`) داخل `AgentRunResult` مع أثر تدقيق كامل لكل خطوة (`ReActStepTrace`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة الحلقة | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **نواة حلقة الوكيل** | حلقة `ReAct` خفيفة ومصرحة الخطوات فوق `httpx` و`OpenAI Responses API` (`strict: true`) مع مخرج `Pydantic v2` نهائي | أطر رسم الحالة (`LangGraph` في المحطة `06`) عند الحاجة للتفرع الدائم ونقاط الحفظ (`Checkpointing`) | حلقة `while True:` بلا `StopReason` صريح أو محاكاة النموذج بعبارات `if/elif` نصية |
| **كاشف الدورات (`Cycle Detector`)** | بصمة `SHA-256` معيارية لزوج `(tool_name, sorted_args)` توقف الاستدعاء المكرر قبل التنفيذ برمز `CYCLE_DETECTED` | كاشف دلالي إضافي عند أدوات البحث النصي الحر التي تتغير صياغتها قليلاً | مقارنة السلاسل الخام للمعاملات (تنكسر عند تغير ترتيب مفاتيح JSON) |
| **التصحيح الذاتي لأخطاء الأدوات** | إرجاع حمولة `is_error=True` مع `error_code` و`hint` توجيهي ضمن سقف `max_steps` | تصعيد مباشر لبشري عند أخطاء التفويض أو التعديل المالي | إخفاء خطأ التحقق أو إنهاء العملية باستثناء غير معالج |
| **قواطع الميزانية (`Circuit Breakers`)** | ثلاثية حماية: `max_steps` + `max_total_tokens` (عبر `tiktoken`) + `max_cost_usd` | حدود إنفاق مركزية لكل مستأجر في بوابة API الإنتاجية | الاعتماد على مهلة الشبكة (`timeout`) كحارس وحيد للتكلفة |
| **اختبارات الموثوقية** | أشرطة مسارات متعددة الدورات (`recorded_react_trajectories.json`) عبر `respx` تغطي النجاح والتعافي والتكرار والسقوف | تقييم ليلي حي على عينة من الحالات الحرجة | اختبارات تنجح فقط لأن الكود يضم علم `force_stuck=True` مصطنعاً |

> **متى لا تستخدم حلقة `ReAct` ذاتية التوجيه؟ (`When NOT to Use`)**
> لا تستخدم حلقة وكيل حر (`ReAct`) إذا كانت الخطوات معروفة وثابتة مسبقاً (مثل: استعلم الطلب ثم افحص السياسة ثم احسب الاسترداد بالترتيب نفسه لكل طلب). في تلك الحالة يكون سير العمل الحتمي أو المركّب (المحطتان `01` و`01b`) أرخص وأسرع وأعلى موثوقية؛ استخدم حلقة `ReAct` فقط عندما يعتمد اختيار الأداة التالية على نتيجة الملاحظة السابقة أو عند الحاجة للتعافي الديناميكي من أخطاء الاستعلام.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    G["هدف المستخدم + مخططات أدوات strict: true"] --> B{"1. فحص قواطع الرموز والتكلفة<br/>(tiktoken + max_cost_usd)"}
    B -- "تجاوز السقف" --> H1["توقف آمن:<br/>TOKEN_BUDGET_EXCEEDED / COST_BUDGET_EXCEEDED"]
    B -- "ضمن الميزانية" --> LLM["2. طلب httpx POST إلى Responses API<br/>(Live API أو respx VCR)"]
    LLM --> DEC{"3. هل توجد function_call؟"}
    DEC -- "لا (إجابة نهائية)" --> VAL["التحقق عبر FinalOpsAnswer (Pydantic v2)"]
    VAL --> DONE["AgentRunResult(COMPLETED)"]
    DEC -- "نعم" --> GUARD{"4. فحص max_steps<br/>+ بصمة SHA-256 للتكرار"}
    GUARD -- "تجاوز max_steps" --> H2["توقف آمن: MAX_STEPS_EXCEEDED"]
    GUARD -- "تكرار معياري" --> H3["توقف آمن: CYCLE_DETECTED"]
    GUARD -- "مسموح" --> EXEC["5. تنفيذ الأداة والتحقق عبر Pydantic v2<br/>(نجاح أو is_error + hint للتصحيح الذاتي)"]
    EXEC --> B
```

### 1. تراكم مخاطرة الخطأ عبر الخطوات المتعددة

إذا كان لكل خطوة في حلقة الوكيل احتمال خطأ غير معالج $\epsilon \in (0, 1)$، فإن احتمال فشل سلسلة من $S$ خطوة متتابعة يزداد أسياً ما لم تُضبط الحلقة بسقف `max_steps` وبآلية تصحيح ذاتي:

$$P(\text{failure in } S \text{ steps}) = 1 - (1 - \epsilon)^S$$

فعند $\epsilon = 0.05$، يرتفع احتمال الفشل من $9.75\%$ في مهمتين إلى $40.1\%$ في `10` خطوات؛ ولهذا فإن إبقاء `max_steps` صغيراً ومحدوداً مع تغذية أخطاء التحقق المهيكلة هو شرط أساسي لموثوقية الوكلاء.

### 2. الحد الأعلى لتكلفة الحلقة (`Upper Cost Bound`)

عند فرض سقف رموز `max_total_tokens` وسقف مالي صريح `max_cost_usd`، ومع تسعيرة الإدخال $r_{\text{in}}$ والإخراج $r_{\text{out}}$ لكل مليون رمز، يُضمن توقف الجلسة قبل تجاوز الميزانية عند:

$$C_{\text{run}} = \frac{T_{\text{in}}}{10^6}\,r_{\text{in}} + \frac{T_{\text{out}}}{10^6}\,r_{\text{out}} \;\le\; C_{\max}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. حلقة تكرار مع إعادة ترتيب مفاتيح JSON** | استدعاء `get_order_status` مرات متتالية رغم فشل المقارنة النصية | مقارنة `raw_arguments` كنص خام دون تطبيع | استخدام `canonical_tool_signature()` عبر `json.dumps(..., sort_keys=True)` وبصمة `SHA-256` |
| **2. توقف الجلسة بسبب `amount_sar=true`** | انهيار الدالة أو قبول `1 SAR` بدلاً من رفض القيمة | غياب حارس `bool`-as-`int` وغياب تغذية الخطأ للنموذج | فرض `StrictInt` + `_reject_bool_as_int()` وإرجاع `VALIDATION_ERROR` مع `hint` ليصحّح النموذج في الدورة التالية |
| **3. تضخم الفاتورة داخل عدد قليل من الخطوات** | `steps_executed == 3` لكن استهلاك الرموز تجاوز الميزانية المسموحة | الاعتماد على `max_steps` وحده دون عداد `tiktoken` | فحص `max_total_tokens` و`max_cost_usd` قبل وبعد كل طلب `httpx` |
| **4. عودة إجابة نهائية غير مهيكلة** | فشل النظام المستهلك عند قراءة `verdict` أو `refund_sar` | قبول النص الحر دون تحقق من المخطط النهائي | فرض `FinalOpsAnswer.model_validate_json()` وإصدار `INVALID_FINAL_OUTPUT` عند المخالفة |
| **5. اختلاط وضع الاختبار بالوضع الحي** | تنفيذ اختبارات CI باستدعاءات مدفوعة أو اعتقاد المستخدم أن VCR استدعاء حي | غياب لافتة وضع تشغيل صريحة ومصدر مفاتيح واضح | طباعة `build_runtime_mode_banner()` (`MODE=LIVE_API` مقابل `MODE=OFFLINE_VCR_CASSETTE`) في كل تشغيل |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/single_agent_react.py`](examples/single_agent_react.py) عبر `httpx` الحقيقي بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم متغيرات البيئة) ويشغّل حلقة `ReAct` حقيقية ضد `OpenAI Responses API` بأدوات `strict: true`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط المسارات متعدد الدورات ([`examples/fixtures/recorded_react_trajectories.json`](examples/fixtures/recorded_react_trajectories.json)) عبر `respx` فوق `httpx` لاختبار المسار الطبيعي والتصحيح الذاتي وكاشف الدورات وقواطع الخطوات والتكلفة دون اتصال شبكي.

```bash
# تشغيل حلقة ReAct والسيناريوهات المسجلة عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/single_agent_react.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_single_agent_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القراءة والقرارات المعمارية (30 دقيقة):** فهم حلقة `ReAct`، وتراكم المخاطرة عبر الخطوات، وبصمة `SHA-256` المعيارية، وقواطع الرموز والتكلفة.
2. **البناء والتشغيل في Colab (45 دقيقة):** تنفيذ [`notebook.ipynb`](notebook.ipynb) لتتبع المسار الطبيعي (`3` خطوات) والمسار الثنائي اللغة ومسار التصحيح الذاتي.
3. **كسر وتشخيص الأخطاء (30 دقيقة):** التحقق من توقف `CYCLE_DETECTED` عند إعادة ترتيب مفاتيح JSON، وتفعيل `MAX_STEPS_EXCEEDED` و`TOKEN_BUDGET_EXCEEDED` و`COST_BUDGET_EXCEEDED`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — تصميم حلقة الوكيل المفرد ومعايير التوقف الآمن وتقييد الاستقلالية.
- [OpenAI Agents SDK — Python Docs](https://openai.github.io/openai-agents-python/) — توثيق رسمي لبناء حلقة وكيل فردي موثوقة ومحدودة الخطوات.
- [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — إدارة دورات استدعاء الأدوات وإلحاق `function_call_output` بسجل المحادثة.
- [OpenAI API — Structured Outputs Guide](https://developers.openai.com/api/docs/guides/structured-outputs) — فرض عقود `JSON Schema` صارمة للأدوات والمخرجات النهائية.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — التحقق الصارم من معاملات الأدوات ومن عقد `FinalOpsAnswer`.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — اختبار مسارات الوكيل متعددة الدورات عبر أشرطة `HTTP` مسجلة حتمياً.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — دمج الأدوات والاسترجاع ضمن سير عمل الوكيل العملي.
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — تطبيق عملي لتدفق وكيل واحد بحلقة تحكم واضحة تمهيداً للمستوى المتوسط.

[المحطة السابقة: إدارة الحالة والسياق](../04-state-and-context-management/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-single-agent-safe-tool/README.md) · [المحطة التالية: التخطيط والتنسيق](../../level-2-intermediate/06-planning-and-orchestration/README.md)
