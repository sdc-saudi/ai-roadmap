[المحطة السابقة: الفرق بين الوكيل وسير العمل الثابت](../01-agent-vs-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استدعاء الأدوات والدوال](../02-tool-function-calling/README.md)

# سير العمل الوكيلي المركب (`Composable Agentic Workflows`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/01b-composable-agentic-workflows/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` مفاهيم الأنماط الخمسة والرياضيات + `50 د` بناء وتشغيل الأنماط غير المتزامنة في Colab + `25 د` اختبار البوابات وقاطع الدائرة + `30 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | الفرق بين الوكيل وسير العمل الثابت ([`01-agent-vs-workflow`](../01-agent-vs-workflow/README.md)) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/composable_workflows.py`](examples/composable_workflows.py) · [`examples/fixtures/recorded_patterns_cassette.json`](examples/fixtures/recorded_patterns_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_composable_workflows_checkpoint.py`](tests/test_composable_workflows_checkpoint.py) |

## المشكلة الهندسية: الجسر المفقود بين الاستدعاء الأحادي والوكيل المفتوح

كثير من الفرق الهندسية تقع في ثنائية خاطئة: إما حشر المهمة بأكملها في استدعاء نموذج لغوي واحد ضخم يفشل عند تعدد المتطلبات، أو القفز مباشرة إلى وكيل مستقل مفتوح الحلقة يتذبذب في الكمون والتكلفة ويصعب تدقيقه. في الإنتاج الفعلي، تقع الغالبية العظمى من تطبيقات الذكاء الاصطناعي الناجحة في المنطقة الذهبية بين الطرفين: **سير العمل الوكيلي المركب (`Composable Agentic Workflows`)**.

تعتمد هذه المحطة على الأنماط المعيارية الخمسة التي وثّقتها `Anthropic` في مرجعها الهندسي، وتبنيها كلها بشيفرة بايثون غير متزامنة (`asyncio` + `httpx.AsyncClient` + `Pydantic v2` + `enforce_openai_strict_schema()`) قابلة للتشغيل محلياً وفي Colab:
1. **تسلسل الأوامر مع بوابات التحقق البرمجية (`Prompt Chaining + Programmatic Gates`):** تقسيم المهمة إلى مراحل متتابعة تفصل بينها بوابة شيفرة حتمية توقف التسربات الأمنية (`10.x.x.x` أو `sk-...`) فورياً أو تطلب إصلاحاً مقيداً قبل الانتقال للخطوة التالية.
2. **التوجيه المتخصص (`Routing`):** تصنيف مهيكل صارم يوجه الطلب إلى النموذج والطبقة المناسبة (`tier_fast` مقابل `tier_reasoning`) مع منع خفض طبقة الحوادث الأمنية عبر `@model_validator`.
3. **التوازي عبر `asyncio.gather` (`Parallelization`):** يغطي كلاً من **التقسيم (`Sectioning`)** لتنفيذ مراجعات مستقلة متوازية ودمجها في تقرير موحد، و**التصويت بالنصاب (`Voting`)** لرفع موثوقية قرارات النشر عالية الخطورة.
4. **المنسق والعمال (`Orchestrator-Workers`):** تفكيك ديناميكي لمهمة مفتوحة النطاق إلى مهام فرعية ينفذها عمال متوازون ثم يجمعها مُركِّب نهائي (`Synthesizer`).
5. **المقيّم والمحسّن (`Evaluator-Optimizer`):** حلقة تنقيح تكرارية محكومة بعتبة تقارب صريحة (`target_score >= 0.85`) و**قاطع دائرة صارم (`max_iterations`)** يمنع الدوران اللانهائي عند تعثر التحسن.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| النمط المركب | متى يكون خيارك الافتراضي؟ | التكوين الإنتاجي الموصى به (أواخر 2026) | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **1. `Prompt Chaining`** | مهمة متعددة المراحل تتطلب فحص جودة أو أمان بين كل مرحلة والتي تليها | بوابة شيفرة حتمية (`validate_chain_gate`) + إصلاح مقيد (`max_repairs <= 1`) أو إيقاف فوري (`Fail-Fast`) | تمرير مخرج الخطوة الأولى خاماً للخطوة الثانية دون فحص تسريب أسرار أو اكتمال حقول |
| **2. `Routing`** | حركة مختلطة تجمع بين أسئلة بسيطة وحوادث أمنية أو تشغيلية عالية المخاطر | مصنف سريع بعقد `Pydantic v2` يمنع خفض طبقة الأمان (`tier_reasoning` للحوادث الحرجة) | إرسال جميع الطلبات إلى أغلى نموذج تفكير أو السماح للمصنف بتخفيض الحوادث الأمنية |
| **3. `Parallelization`** | مراجعات متعددة الجوانب (`Sectioning`) أو قرارات موافقة حرجة (`Voting`) | `asyncio.gather` فوق `httpx.AsyncClient` وعدد مصوتين فردي (`3` أو `5`) بنصاب أغلبية واضح | تنفيذ المراجعات المستقلة بالتسلسل أو استخدام عدد مصوتين زوجي يسبب تعادلاً غامضاً |
| **4. `Orchestrator-Workers`** | مهمة معقدة لا يُعرف عدد مهامها الفرعية مسبقاً قبل قراءة الهدف | مخطط صارم بحد أقصى للعمال (`2–5`) + تنفيذ متوازٍ + مُركّب نهائي يتحقق من تغطية كل عامل | السماح للمنسق بتوليد عدد غير مقيد من العمال أو إطلاق عمال متداخلين بلا سقف زمني |
| **5. `Evaluator-Optimizer`** | صياغة سياسات أو نصوص امتثال ذات معيار تقييم واضح وقابل للتحسن | مقيّم منفصل بطبقة `tier_reasoning` + عتبة قبول `target_score` + قاطع دائرة `max_iterations` | حلقة تحسين مفتوحة دون `max_iterations` أو استخدام النموذج نفسه لتقييم نصه دون معيار صريح |

> **متى لا تستخدم سير عمل مركباً؟ (`When NOT to Use`)**
> لا تفكّك مهمة بسيطة إلى سلسلة من 4 أو 5 استدعاءات مركبة إذا كان **استدعاء واحد مهيكل (`Single-Pass Structured Output`)** يحقق الدقة المطلوبة بالفعل. كل عقدة إضافية تضيف زمن شبكة وتكلفة رموز وسطوح فشل جديدة. كذلك لا تحشر مهمة بحث استكشافي متغيرة الأدوات داخل سلسلة ثابتة؛ في تلك الحالة استخدم وكيلاً مقيداً بأدوات قراءة فقط كما في المحطة `01`.

---

## مخططات الأنماط الخمسة والرياضيات الداعمة

### 1. تسلسل الأوامر مع بوابة التحقق (`Prompt Chaining`) والتوجيه (`Routing`)

```mermaid
flowchart LR
    IN["طلب أو حادثة واردة"] --> S1["Step 1: توليد المسودة (Draft)"]
    S1 --> GATE{"بوابة التحقق البرمجية (Gate)"}
    GATE -- "مخالفة مع allow_repair" --> REP["إصلاح مقيد (max_repairs=1)"]
    REP --> GATE
    GATE -- "مخالفة دون إصلاح" --> ERR["ChainGateFailedError — توقف آمن"]
    GATE -- "اجتياز البوابة" --> S2["Step 2: اعتماد ونشر الملخص التنفيذي"]
```

```mermaid
flowchart LR
    REQ["طلب تشغيلي وارد"] --> CLS["المصنف الصارم (RouteClassification)"]
    CLS -- "billing_faq" --> FAST["معالج الفوترة — tier_fast (gpt-4.1-mini)"]
    CLS -- "sre_incident" --> SRE["معالج الحوادث — tier_reasoning (o4-mini)"]
    CLS -- "security_escalation" --> SEC["الاستجابة الأمنية — tier_reasoning (o4-mini)"]
```

### 2. التوازي (`Sectioning` و`Voting`) والمنسق والعمال (`Orchestrator-Workers`) والمقيّم والمحسّن (`Evaluator-Optimizer`)

```mermaid
flowchart LR
    BRIEF["ملخص إطلاق منتج"] --> P1["PDPL Compliance"]
    BRIEF --> P2["Security Posture"]
    BRIEF --> P3["Arabic UX Clarity"]
    P1 --> MRG["دمج التقرير الموحد (asyncio.gather)"]
    P2 --> MRG
    P3 --> MRG
    CHG["طلب تغيير إنتاجي"] --> V1["Voter 1"]
    CHG --> V2["Voter 2"]
    CHG --> V3["Voter 3"]
    V1 --> QRM["نصاب الأغلبية (Quorum >= 2/3)"]
    V2 --> QRM
    V3 --> QRM
```

```mermaid
flowchart LR
    OBJ["هدف ترحيل سحابي"] --> ORCH["Orchestrator — تخطيط ديناميكي"]
    ORCH --> W1["Worker 1"]
    ORCH --> W2["Worker 2"]
    ORCH --> W3["Worker 3"]
    W1 --> SYN["Synthesizer — تقرير موحد"]
    W2 --> SYN
    W3 --> SYN
```

```mermaid
flowchart LR
    PRM["متطلب سياسة امتثال"] --> OPT["Generator / Optimizer"]
    OPT --> EVL["Evaluator (Rubric Score)"]
    EVL -- "score >= target_score" --> DONE["Converged — اعتماد المسودة"]
    EVL -- "score < target_score و iter < max" --> OPT
    EVL -- "بلوغ max_iterations" --> BRK["Circuit Breaker — إيقاف آمن"]
```

### 1. رياضيات رفع الموثوقية عبر التصويت بالنصاب (`Majority Voting Reliability`)

إذا كان لدى كل مقيّم مستقل احتمال اتخاذ القرار الصحيح $p > 0.5$ وكان عدد المصوتين الفردي $n$ ونصاب الأغلبية $q = \lceil n / 2 \rceil$، فإن احتمال صحة قرار الأغلبية هو:

$$P_{\text{vote}}(n, p) = \sum_{k=q}^{n} \binom{n}{k} p^{k} (1 - p)^{n - k}$$

عندما تكون دقة المقيّم الفردي $p = 0.85$، فإن التصويت بثلاثة مقيّمين مستقلين ($n = 3$، $q = 2$) يرفع الدقة إلى:

$$P_{\text{vote}}(3, 0.85) = 3(0.85)^2(0.15) + (0.85)^3 = 0.3251 + 0.6141 = 0.9392$$

وهو خفض يتجاوز `59%` في معدل الأخطاء مقارنة بمقيّم واحد، بزمن تنفيذ يساوي زمن أبطأ مصوّت فقط بفضل `asyncio.gather`.

### 2. تقليص الكمون بالتقسيم المتوازي (`Parallel Sectioning Speedup`)

عند تنفيذ $m$ مراجعات مستقلة أزمنتها $L_1, L_2, \dots, L_m$ بالتوازي عبر `asyncio.gather` بدلاً من التسلسل، ينخفض زمن المسار الحرج إلى الحد الأقصى بدلاً من المجموع:

$$L_{\text{seq}} = \sum_{j=1}^{m} L_j, \qquad L_{\text{par}} = \max_{1 \le j \le m} L_j, \qquad S = \frac{L_{\text{seq}}}{L_{\text{par}}}$$

في معمل هذه المحطة، ينخفض الزمن المسجل لثلاث مراجعات إطلاق (`265.0 + 310.5 + 229.3 = 804.8 ms`) إلى `310.5 ms` فقط بتسريع فعلي قدره `2.59x`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب أسرار أو عناوين داخلية بين مراحل السلسلة** | ظهور `10.x.x.x` أو `sk-...` في ملخص العميل المنشور بالخطوة الثانية | غياب بوابة تحقق برمجية حتمية تفحص مخرج الخطوة الأولى قبل التمرير | فرض `validate_chain_gate()` بين الخطوتين مع وضع `Fail-Fast` أو إصلاح مقيد بمحاولة واحدة |
| **2. خفض تصنيف الحوادث الأمنية لطبقة النموذج السريع** | معالجة بلاغ تسريب مفتاح عبر `tier_fast` دون تصعيد أمني | الاعتماد على التوجيه النصي دون قيود متقاطعة بين `route` و`model_tier` | فرض `@model_validator` في `RouteClassification` يرفض `tier_fast` لأي `security_escalation` أو `sre_incident` |
| **3. تآكل التوازي بسبب تنفيذ متسلسل بالخطأ** | زمن تنفيذ `Sectioning` يساوي مجموع أزمنة المراجعات الثلاث (`~805 ms`) | استخدام `await` داخل حلقة `for` بدلاً من جدولة المهام معاً | تجميع المهام المتوازية عبر `asyncio.gather(...)` فوق `httpx.AsyncClient` |
| **4. تعادل الأصوات أو تحيز مقيّمين متطابقين** | قرارات غير محسومة (`2 مقابل 2`) أو أخطاء مترابطة متطابقة | استخدام عدد مصوتين زوجي أو عدم فرض حد أدنى فردي وتنويع زاوية التدقيق | رفض الأعداد الزوجية برمجياً (`num_voters >= 3` وفردي) وتسجيل `dissent_rationales` للمراجعة |
| **5. حلقة `Evaluator-Optimizer` لا تنتهي أبداً** | تذبذب النتيجة بين `0.42` و`0.54` مع استنزاف مستمر للرصيد | ربط الحلقة بشرط `while not verdict.passed` دون سقف تكرار | فرض قاطع دائرة صريح `max_iterations` يعيد `stopped_by_circuit_breaker=True` للتصعيد البشري |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/composable_workflows.py`](examples/composable_workflows.py) بشكل غير متزامن كامل (`httpx.AsyncClient`) عبر المسار نفسه بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ مفتاح `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم من متغيرات البيئة) ويرسل طلبات فعلية إلى `OpenAI Responses API` بمخطط `strict: true`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل ([`examples/fixtures/recorded_patterns_cassette.json`](examples/fixtures/recorded_patterns_cassette.json)) عبر `respx` فوق `httpx.AsyncClient` لتجربة جميع الأنماط الخمسة وحالات الفشل وقاطع الدائرة دون اتصال شبكي.

```bash
# تشغيل الأنماط الخمسة كاملة عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/composable_workflows.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_composable_workflows_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **المفاهيم والرياضيات (30 دقيقة):** استيعاب الأنماط الخمسة ومتى تختار كل نمط، ومعادلات التصويت بالنصاب وتسريع التوازي.
2. **معمل الأنماط الخمسة في Colab (50 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) لمراقبة التسلسل والتوجيه والتقسيم والتصويت والمنسق والعمال والمقيّم والمحسّن.
3. **اختبار البوابات وقاطع الدائرة (25 دقيقة):** اختبار رفض بوابة السلسلة في وضع `Fail-Fast`، وحماية `RouteClassification`، وإيقاف `Evaluator-Optimizer` عند `max_iterations`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` ومهام [`assignment.md`](assignment.md) واجتياز جميع اختبارات `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المرجع الأساسي للأنماط الخمسة لسير العمل الوكيلي المركب (`Chaining`، `Routing`، `Parallelization`، `Orchestrator-Workers`، `Evaluator-Optimizer`).
- [OpenAI Agents SDK (Python)](https://openai.github.io/openai-agents-python/) — التوثيق الرسمي لبناء تدفقات التحويل والتنسيق وحواجز الأمان في بايثون.
- [OpenAI Platform — Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — فرض مخطط `JSON Schema` الصارم (`strict: true`) في كل عقدة من عقد سير العمل.
- [OpenAI Platform — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — إرشادات الاعتمادية وتقليص الكمون وإدارة حدود المحاولات في الإنتاج.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — تعريف العقود الصارمة المتداخلة ومدققات `@model_validator`.
- [HTTPX Documentation](https://www.python-httpx.org/) — استخدام `httpx.AsyncClient` مع `asyncio.gather` لتنفيذ استدعاءات متوازية عالية الكفاءة.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — تنفيذ التوجيه والتسلسل والتوازي وحلقات التحسين عملياً على رسوم التدفق.
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — بناء أنظمة وكيلة عملية تربط الأدوات ومصادر البيانات بشكل موثوق.

[المحطة السابقة: الفرق بين الوكيل وسير العمل الثابت](../01-agent-vs-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: استدعاء الأدوات والدوال](../02-tool-function-calling/README.md)
