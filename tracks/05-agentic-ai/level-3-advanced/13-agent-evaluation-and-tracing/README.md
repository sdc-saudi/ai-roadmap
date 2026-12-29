[المحطة السابقة: الوكلاء طويلو التشغيل والتعافي من الأخطاء](../12-long-running-agents-and-recovery/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حقن الأوامر وأمن الأدوات](../14-prompt-injection-and-tool-security/README.md)

# المحطة 13 — تقييم وتتبع مسارات الوكلاء (`Agent Evaluation and Tracing`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/13-agent-evaluation-and-tracing/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معمارية OpenTelemetry GenAI وحساب المسار الحرج + `45 د` بناء `PIIRedactingSpanProcessor` و`JsonlLangfuseExporter` في Colab + `30 د` تقييم مسارات الأدوات المتوازية و`p50`/`p95` عبر `numpy` + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [الوكلاء طويلو التشغيل والتعافي من الأخطاء (`12`)](../12-long-running-agents-and-recovery/README.md) · [حالات اختبار الوكلاء (`10`)](../../level-2-intermediate/10-agent-test-cases/README.md) |
| **الحزم الفعلية** | `opentelemetry-sdk>=1.27`، `pydantic>=2.9`، `numpy>=2.0`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) · [`assignment.md`](assignment.md) · [`tests/test_agent_tracing_checkpoint.py`](tests/test_agent_tracing_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما ينجح وكيلان في الوصول إلى الإجابة النهائية الصحيحة، لكن أحدهما ينفّذ ثلاث أدوات قراءة بالتوازي خلال `665 ms` بتكلفة `800` رمز ودقة أدوات `100%`، بينما يستهلك الآخر `950 ms` و`1450` رمزاً بسبب استدعاء أداة خاطئة فاشلة (`wrong_weather_tool`) وجولة استدلال زائدة، فالنظر إلى نص الإجابة النهائية وحده يُعمي الفريق عن تدهور صامت في التكلفة وزمن الاستجابة والموثوقية.

تظهر ثلاث ثغرات متكررة في محاولات التتبع الساذجة داخل الإنتاج:

1. **جمع أزمنة النطاقات جمعاً خطياً ساذجاً (`Naive Sum Overcounting`):** عند تنفيذ أدوات متعددة بالتوازي (مثل `get_order` بزمن `60 ms` و`search_kb` بزمن `140 ms` و`check_inventory` بزمن `90 ms`)، يعطي الجمع البسيط لأزمنة الأوراق `290 ms` للفرع وحده (`800 ms` إجمالاً) بينما الزمن الحقيقي الذي عطّل استجابة المستخدم هو زمن **المسار الحرج (`Critical Path`)** في الرسم البياني الموجه لنطاقات التتبع (`140 ms` للفرع المتوازي و`665 ms` للمسار كاملاً).
2. **تسرب البيانات الشخصية والمفاتيح السرية إلى منصات المراقبة:** إرسال سياق المستخدم ومعاملات الأدوات مباشرة إلى مخازن التتبع يسرّب أرقام الهوية الوطنية، والجوال السعودي، والآيبان، ومفاتيح `sk-proj-*` و`ghp_*` و`hf_*` إلى سجلات خارجية دائمة، بينما تؤدي التعبيرات النمطية غير الحذرة إلى إتلاف معرّفات `trace_id` الست عشرية (`32-hex`) أو بصمات `SHA-256` (`64-hex`).
3. **غياب المعيار المفتوح وكشف الشجرة المكسورة:** بناء مسجّل مخصص بأسماء حقول اعتباطية يقفل النظام على أداة مراقبة واحدة، كما أن إسقاط نطاق أب أو نسيان تمرير السياق (`trace.set_span_in_context`) يخلّف نطاقات يتيمة (`Orphan Spans`) تكسر شجرة التنفيذ بصمت.

الحل الإنتاجي المعتمد في هذه المحطة يبني خط أنابيب مراقبة وتقييم متكاملاً فوق **`opentelemetry-sdk`** الحقيقي:
- **تتبع معياري بسمات `GenAI Semantic Conventions` (`gen_ai.*`):** ربط حقيقي بين `TracerProvider` و`trace.set_span_in_context` بمعرّفات `32-hex` (`trace_id`) و`16-hex` (`span_id` و`parent_span_id`) وسمات `gen_ai.system` و`gen_ai.request.model` و`gen_ai.operation.name` و`gen_ai.tool.name` و`gen_ai.usage.input_tokens` و`gen_ai.usage.output_tokens` مع ساعة حتمية قابلة للحقن (`clock: Callable[[], float] = time.monotonic`) دون أي `time.sleep`.
- **معالج حجب مسبق قبل التصدير (`PIIRedactingSpanProcessor`):** يرث من `SpanProcessor` ويحجب الأسرار والبيانات الشخصية السعودية بحدود hex آمنة (`(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])`) قبل وصول نطاق التتبع (`Span`) إلى `SimpleSpanProcessor` والمصدّر.
- **مصدّر `JsonlLangfuseExporter` ومحرك `TraceEvaluator` الموحد:** يصدّر نطاقات التتبع بصيغة JSONL متوافقة مع Langfuse، ويحسب بدقة **`critical_path_ms`**، و**`tool_ok_rate`**، و**`find_orphan_spans`**، و**`tool_precision`**، و**`tool_recall`**، و**`step_efficiency`**، ومئينات **`p50`/`p95`** عبر `numpy.percentile`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة المراقبة والتقييم | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **بروتوكول التتبع وسماته** | `opentelemetry-sdk` مع سمات `gen_ai.*` القياسية وتصدير `OTLP` أو `JSONL` متوافق مع Arize Phoenix / Langfuse | `Langfuse SDK` المباشر في النماذج الأولية السريعة عندما لا توجد بنية OpenTelemetry موحدة للشركة | بناء `dataclass` مخصص معزول عن OpenTelemetry أو كتابة سجلات نصية مسطحة بلا `parent_span_id` |
| **حجب البيانات الحساسة** | `SpanProcessor` مخصص قبل التصدير (`PIIRedactingSpanProcessor`) بحدود hex آمنة لحماية `trace_id` و`SHA-256` | بوابة `OTel Collector` المركزية (`transform/redaction` processor) عند توحيد الحجب عبر عشرات الخدمات | إرسال المدخلات الخام إلى السحابة أولاً ثم محاولة حذفها لاحقاً، أو استخدام regex بسيط `\d{10}` يتلف التجزئات الست عشرية |
| **قياس زمن الاستجابة** | **زمن المسار الحرج (`critical_path_ms`)** عبر الرسم البياني لنطاقات التتبع مع مئينات **`p50` و`p95`** عبر `numpy` | مقارنة `wall-clock` للنطاق الجذري فقط في التشغيلات التسلسلية البحتة الخالية من التوازي | جمع `sum(duration_ms)` لجميع نطاقات التتبع أو الاعتماد على المتوسط الحسابي (`Mean`) وحده لإخفاء ذيل التأخير `p95` |
| **مراقبة صحة الأدوات** | دمج `tool_ok_rate` و`tool_precision` و`tool_recall` و`step_efficiency` و`find_orphan_spans` في بوابة `CI` | إضافة عينات مراجعة بشرية (`Human Annotation Queue`) لمسارات الفشل الغامضة | الاكتفاء بمقياس نجاح المهمة النهائية (`task_success`) دون فحص الأدوات الفاشلة أو النطاقات اليتيمة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُنشئ بنية OpenTelemetry متعددة المعالجات وحساب مسار حرج على رسم بياني لنطاقات التتبع لمكالمة نموذج لغوي واحدة مباشرة بلا أدوات أو فروع متوازية؛ ففي تلك الحالة يكفي تسجيل زمن الطلب الفردي وعدد الرموز وحالة الاستجابة. كما لا تُفعّل التصدير المتزامن (`SimpleSpanProcessor`) على حركة مرور عالية التزامن في خوادم الإنتاج المباشرة؛ استبدله بمعالج `BatchSpanProcessor` مع الاحتفاظ بمعالج `SimpleSpanProcessor` للاختبارات الحتمية والتشخيص المحلي فقط.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    CLK["DeterministicClock<br/>(Injectable ns Timestamps)"] --> TP["OTel TracerProvider<br/>(gen_ai.* Attributes)"]
    TP --> PII["PIIRedactingSpanProcessor<br/>(Hex-Safe Secret & Saudi PII Masking)"]
    PII --> SSP["SimpleSpanProcessor"]
    SSP --> EXP["JsonlLangfuseExporter<br/>(SpanRecord + Langfuse JSONL)"]
    EXP --> EV["TraceEvaluator"]
    EV --> CP["DAG Critical Path<br/>critical_path_ms vs leaf_sum_ms"]
    EV --> HL["Health & Trajectory<br/>tool_ok_rate · precision · recall · orphans"]
    EV --> PCT["NumPy Percentiles<br/>p50 / p95 Across Runs"]
```

### هيكل التنفيذ المتوازي للأدوات داخل شجرة نطاقات التتبع

```mermaid
flowchart TD
    ROOT["agent.run [0..665ms] (overhead 15ms)"] --> L1["llm.plan_1 [10..250ms] (240ms)"]
    ROOT --> PAR["agent.parallel_tools [250..390ms] (140ms)"]
    PAR --> T1["get_order [250..310ms] (60ms)"]
    PAR --> T2["search_kb [250..390ms] (140ms — Critical)"]
    PAR --> T3["check_inventory [255..345ms] (90ms)"]
    ROOT --> L2["llm.plan_2 [390..600ms] (210ms)"]
    ROOT --> T4["create_ticket [600..660ms] (60ms)"]
```

### المعادلات الرياضية للمسار الحرج ومقاييس التقييم

1. **زمن المسار الحرج في الرسم البياني لنطاقات التتبع (`Critical Path Latency`):**
   لكل نطاق تتبع $u$ بأبناء $C(u)$، يُحسب الوقت الحصري للأب خارج اتحاد فترات أبنائه $\text{self}(u) = \max\!\left(0,\ d(u) - \left|\bigcup_{c \in C(u)} [s_c, e_c]\right|\right)$، وتُبنى حافة تسلسلية موجهة $a \to b$ بين الأخوين $a, b \in C(u)$ فقط إذا كان $e_a \le s_b$ (أما النطاقات المتداخلة زمنياً فتعمل بالتوازي وتُؤخذ قيمتها العظمى دون جمع):

$$\text{CP}(u) = \text{self}(u) + \max_{\pi \in \Pi(C(u))} \sum_{v \in \pi} \text{CP}(v)$$

   في التشغيل المتوازي النظيف لدينا، يعطي الجمع الساذج لأوراق الشجرة $240 + (60 + 140 + 90) + 210 + 60 = 800\text{ ms}$، بينما يساوي المسار الحرج الفعلي:

$$\text{CP}_{\text{clean}} = 15 + 240 + \max(60,\ 140,\ 90) + 210 + 60 = 665\text{ ms}, \quad \text{Speedup} = \frac{800}{665} \approx 1.203\times$$

2. **مقاييس دقة الأدوات وصحتها وكفاءة الخطوات:**
   إذا كانت $T_{\text{called}}$ قائمة استدعاءات الأدوات، و$U = \text{set}(T_{\text{called}})$، و$E$ مجموعة الأدوات المتوقعة، و$N_{\text{llm}}$ عدد نطاقات النموذج اللغوي، و$N_{\text{opt}}$ العدد المثالي للخطوات:

$$\text{Tool Precision} = \frac{|U \cap E|}{|T_{\text{called}}|}, \qquad \text{Tool Recall} = \frac{|U \cap E|}{|E|}, \qquad \text{Tool OK Rate} = \frac{|\{t \in T_{\text{called}} : \text{status}(t) = \text{ok}\}|}{|T_{\text{called}}|}$$

$$\text{Step Efficiency} = \min\!\left(1,\ \frac{N_{\text{opt}}}{N_{\text{llm}}}\right)$$

3. **مئينات زمن الاستجابة والتكلفة (`p50` و`p95`):**
   لدفعة مكونة من $m$ تشغيلات بأزمنة مسار حرج $\{x_1, \dots, x_m\}$، يُحسب المئين $q \in \{50, 95\}$ عبر الاستيفاء الخطي في `numpy.percentile(x, q)` لضبط اتفاقيات مستوى الخدمة (`SLA`) وكشف ذيول التأخير التي يُخفيها المتوسط الحسابي.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التتبع | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخيم زمن الاستجابة في الأدوات المتوازية** | لوحة المراقبة تُبلغ عن `800 ms` أو `1600 ms` رغم أن العميل استلم الرد خلال `665 ms` | جمع `sum(duration_ms)` لجميع نطاقات التتبع بدلاً من حساب المسار الحرج | تطبيق `compute_critical_path_ms()` الذي يميّز بين الفترات المتسلسلة والمتداخلة بالتوازي |
| **2. ظهور نطاقات يتيمة (`Orphan Spans`)** | انفصال استدعاءات أدوات فرعية خارج شجرة `agent.run` في Phoenix أو Langfuse | نسيان تمرير السياق عبر `trace.set_span_in_context(parent)` عند تشغيل خيوط أو مهام غير متزامنة | تمرير السياق الصريح عند إنشاء كل نطاق تتبع فرعي وتشغيل `find_orphan_spans()` في الاختبارات |
| **3. تسرب الهويات والمفاتيح إلى مخزن التتبع** | ظهور `+9665...` أو `SA...` أو `sk-proj-...` في ملف JSONL أو واجهة Langfuse | تصدير السمات الخام مباشرة دون معالج حجب يسبق `SpanExporter` | إدراج `PIIRedactingSpanProcessor` قبل `SimpleSpanProcessor` / `BatchSpanProcessor` |
| **4. إتلاف معرّفات `trace_id` وبصمات `SHA-256`** | تحول جزء من بصمة تجزئة `64-hex` إلى `[REDACTED_SA_ID]` وتعطل ربط السجلات | استخدام نمط `[12]\d{9}` دون حدود hex سالبة في البداية والنهاية | تقييد جميع الأنماط بحدود `(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])` واختبارها على `trace_id` و`SHA-256` |
| **5. انخفاض صامت في صحة الأدوات وكفاءة الخطوات** | `task_success = 1.0` بينما تتضاعف فاتورة الرموز وزمن `p95` | تجاهل أخطاء الأدوات الداخلية (`status == "error"`) والاستدعاءات الزائدة | فرض عتبات دنيا لمقاييس `tool_ok_rate` و`tool_precision` و`step_efficiency` و`critical_path_p95_ms` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) مساراً نظيفاً بأدوات متوازية ومساراً صاخباً بأداة خاطئة فاشلة فوق `opentelemetry-sdk` الحقيقي مع معالج الحجب المسبق `PIIRedactingSpanProcessor` ومصدّر `JsonlLangfuseExporter` وملخص المئينات عبر `numpy.percentile`.

```bash
# تشغيل التتبع الحتمي ومقارنة المسار الحرج وتلخيص p50/p95
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_tracer_evaluator.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_agent_tracing_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية OpenTelemetry GenAI والمسار الحرج (30 دقيقة):** فهم `trace_id` (`32-hex`) و`span_id` (`16-hex`) وسمات `gen_ai.*` والفرق الرياضي بين `critical_path_ms` والجمع الساذج `leaf_sum_ms`.
2. **التطبيق التفاعلي في Colab (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لتجربة `PIIRedactingSpanProcessor`، والتأكد من عدم إتلاف `SHA-256` و`trace_id`، وفحص ملف JSONL المتوافق مع Langfuse.
3. **تشخيص المسارات الصاخبة والنطاقات اليتيمة و`p50`/`p95` (30 دقيقة):** مقارنة `Clean Parallel Run` أمام `Noisy Serial Run` وحساب توزيعات المئينات عبر `numpy.percentile`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال خلية التحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع اختبارات `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [OpenTelemetry — Traces Concept](https://opentelemetry.io/docs/concepts/signals/traces/) — المعيار المفتوح لهيكلة `trace_id` و`span_id` و`parent_span_id` وانتشار السياق.
- [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) — المواصفات القياسية لسمات `gen_ai.*` للنماذج والأدوات والوكلاء واستهلاك الرموز.
- [OpenTelemetry Python — Instrumentation Guide](https://opentelemetry.io/docs/languages/python/instrumentation/) — الدليل الرسمي لبناء `TracerProvider` و`SpanProcessor` و`SpanExporter` بلغة Python.
- [Arize Phoenix — Agent Tracing & Evaluation Docs](https://arize.com/docs/phoenix) — منصة مفتوحة المصدر مبنية على OpenTelemetry لتتبع مسارات الوكلاء وتقييمها.
- [Langfuse — LLM Observability & Tracing Docs](https://langfuse.com/docs) — توثيق نموذج الملاحظات (`Observations` / `GENERATION` / `SPAN`) وتصدير مسارات الوكلاء.
- [NumPy — Official Documentation](https://numpy.org/doc/stable/) — الحساب العددي الدقيق لمئينات `p50` و`p95` عبر `numpy.percentile`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — تتبع الخطوات الداخلية وقياس دقة مخرجات تطبيقات النماذج اللغوية.
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — تحليل انحراف مسارات الوكلاء وكيفية كشفه بمقاييس التقييم المنهجية.

[المحطة السابقة: الوكلاء طويلو التشغيل والتعافي من الأخطاء](../12-long-running-agents-and-recovery/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حقن الأوامر وأمن الأدوات](../14-prompt-injection-and-tool-security/README.md)
