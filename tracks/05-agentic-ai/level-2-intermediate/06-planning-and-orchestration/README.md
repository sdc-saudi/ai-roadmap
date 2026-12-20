[المحطة السابقة: سير عمل مصغر لوكيل واحد](../../level-1-beginner/05-single-agent-mini-workflow/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بروتوكول سياق النموذج MCP](../07-mcp-concepts-and-servers/README.md)

# المحطة 06 — التخطيط والتنسيق (`Planning & Orchestration`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/06-planning-and-orchestration/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` مفاهيم DAG وخوارزمية Kahn وLangGraph + `45 د` بناء وتجربة Colab + `30 د` إثبات التوازي عبر `asyncio.gather` وإعادة التخطيط الديناميكي + `30 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | [سير عمل مصغر لوكيل واحد (`05-single-agent-mini-workflow`)](../../level-1-beginner/05-single-agent-mini-workflow/README.md) |
| **الحزم الفعلية** | `langgraph>=0.3`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) · [`examples/fixtures/recorded_replan_cassette.json`](examples/fixtures/recorded_replan_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_orchestration_checkpoint.py`](tests/test_orchestration_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في المستوى المبتدئ نفّذ وكيل واحد خطوات متعاقبة داخل حلقة `ReAct` خطية؛ لكن المهام التشغيلية المركبة — مثل تحليل السبب الجذري لحادث `HTTP 503` في منطقة الرياض — تتضمن استعلامات مستقلة (سجلات الخدمة، تاريخ النشر، أثر `SLA`) يضاعف تنفيذها التسلسلي زمن الاستجابة ويفشل بالكامل عند تعطل مصدر واحد. لمعالجة ذلك ننتقل إلى **التخطيط القائم على الرسم البياني الموجّه غير الدوري (`Task DAG`)** فوق **`LangGraph StateGraph`** مع **الفرز الطوبولوجي وفق خوارزمية Kahn** وتنفيذ متزامن حقيقي عبر **`asyncio.gather`** وإعادة تخطيط مهيكلة (`Dynamic Structured Replanning`) عند تعطل عقدة عليا:

1. **الفرز الطوبولوجي وفق خوارزمية Kahn (`Kahn's Topological Waves`):** تفكيك الخطة إلى موجات تنفيذ متوازية مع رفض فوري للدورات الاعتمادية (`Cycles`) والمراجع المجهولة قبل تشغيل أي أداة.
2. **التوازي الفعلي داخل كل موجة (`True asyncio.gather Concurrency`):** إطلاق جميع العقد المستقلة داخل الموجة الواحدة في الوقت نفسه بدلاً من حلقة `for` متسلسلة مقنّعة، مما يخفض زمن المسار الحرج مباشرة.
3. **تنسيق حالة مهيكل عبر `LangGraph StateGraph`:** ربط عقد `validate_plan -> execute_wave -> replan_node -> finalize_report` بحواف شرطية (`Conditional Edges`) تفصل بين المسار الطبيعي وإعادة التخطيط وتمرير الفشل.
4. **إعادة التخطيط الديناميكي المقيّدة (`Bounded Structured Replanning`):** عند فشل `fetch_logs`، يستدعي `replan_node` مخططاً ثنائي الوضع (`OpenAI Responses API` بمخطط `strict: true` عبر `httpx` أو شريط `respx` VCR) لإصدار `ReplanDecision` مدقق عبر `Pydantic v2` يستبدل العقدة الفاشلة ببديل متاح (`fetch_backup_metrics`)، ويعيد التحقق بالفرز الطوبولوجي وفق خوارزمية Kahn مع سقف `max_replans` صارم؛ وإن تعذّر البديل تُوسم العقد التابعة بالحالة `skipped_upstream_failed`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة التنسيق | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **محرك الرسم البياني للحالة** | **`LangGraph StateGraph`** بحالة `TypedDict` صريحة وحواف شرطية قابلة للاختبار | محرك مهام دائم (`Temporal` أو `Prefect`) لسير العمل الطويل الممتد لساعات أو أيام | تنسيق متعدد الخطوات داخل دوال متداخلة بلا حالة صريحة أو مسار استئناف |
| **جدولة الاعتماديات** | **الفرز الطوبولوجي وفق خوارزمية Kahn** لتوليد موجات متوازية وكشف الدورات قبل التنفيذ | `graphlib.TopologicalSorter` من مكتبة بايثون القياسية للخطط الساكنة البسيطة | الوثوق بترتيب قائمة خطوات يولّدها النموذج اللغوي دون فحص الدورات والمراجع |
| **توازي الموجات** | `asyncio.gather(..., return_exceptions=True)` للأدوات المعتمدة على الشبكة وواجهات `HTTP` | `ProcessPoolExecutor` للمهام الثقيلة على المعالج (`CPU-bound`) | تشغيل مهام الموجة بحلقة `for` تسلسلية أو إخفاء الأخطاء بتأخيرات `sleep` مصطنعة |
| **إعادة التخطيط الديناميكي** | مخرج مهيكل `ReplanDecision` (`Pydantic v2` + `strict: true`) مقيّد بسقف `max_replans` ويعاد فحصه بخوارزمية Kahn | سياسة احتياطية حتمية (`Static Fallback Map`) للأنظمة المالية عالية الحتمية | السماح بإعادة تخطيط غير محدودة أو قبول مخطط جديد من النموذج دون فحص الدورات |
| **تمرير الفشل (`Failure Propagation`)** | وسم العقد التابعة فوراً بالحالة `skipped_upstream_failed` عند نفاد `max_replans` أو تعطيل إعادة التخطيط | تعبئة قيم افتراضية جزئية فقط للعقد الاختيارية المصرح بها (`optional=True`) | تشغيل عقدة التقرير النهائي بمدخلات ناقصة أو سلاسل فارغة تنتج هلوسة تشغيلية |

> **متى لا تستخدم التخطيط بالرسم البياني وإعادة التخطيط الديناميكي؟ (`When NOT to Use`)**
> لا تُعقّد النظام باستخدام `DAG` و`LangGraph` وإعادة تخطيط عبر نموذج لغوي إذا كان سير العمل خطياً ثابتاً من خطوتين أو ثلاث لا تتفرع فيها الاعتماديات ولا تملك بدائل تنفيذية (`Fallbacks`). في تلك الحالات يكون خط أنابيب حتمي بسيط (`async def` منظم مع `retry` قياسي) أسرع وأرخص وأسهل صيانة؛ اعتمد تنسيق `DAG` وإعادة التخطيط فقط عند وجود مهام مستقلة قابلة للتوازي وأدوات بديلة حقيقية تستدعي قراراً تكيفياً عند الأعطال.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    S["START"] --> V["validate_plan<br/>الفرز الطوبولوجي وفق خوارزمية Kahn"]
    V --> W["execute_wave<br/>تنفيذ متزامن عبر asyncio.gather"]
    W --> C1{"هل فشلت عقدة وإعادة التخطيط<br/>مفعلة وضمن max_replans؟"}
    C1 -- "نعم" --> R["replan_node<br/>OpenAI strict: true / respx VCR<br/>+ إعادة فحص Kahn"]
    C1 -- "لا — بقيت موجات" --> W
    C1 -- "لا — اكتملت الموجات" --> F["finalize_report<br/>COMPLETED / FAILED_WITH_PROPAGATION"]
    R --> C2{"هل المخطط البديل صالح<br/>وخالٍ من الدورات؟"}
    C2 -- "نعم" --> W
    C2 -- "لا (دورة أو إلغاء)" --> F
    F --> E["END"]
```

### 1. التعقيد الزمني للفرز الطوبولوجي وفق خوارزمية Kahn

لرسم بياني يحتوي على $|V|$ مهمة و$|E|$ علاقة اعتمادية (`depends_on`)، يزور **الفرز الطوبولوجي وفق خوارزمية Kahn** كل عقدة وكل حافة مرة واحدة بالضبط بتعقيد زمني ومكاني خطي:

$$T_{\text{Kahn}} = O(|V| + |E|)$$

إذا انتهت الخوارزمية بعدد عقد مزارة أقل من $|V|$، فهذا برهان رياضي قاطع على وجود دورة اعتمادية (`Cycle`) بين العقد ذات الدرجة الداخلة المتبقية $d_{\text{in}}(v) > 0$، فيُرفض المخطط فوراً قبل تنفيذ أي أداة.

### 2. التسريع عبر المسار الحرج وتوازي الموجات (`Critical-Path Speedup`)

عند تقسيم العقد إلى $W$ موجة طوبولوجية وتنفيذ عقد كل موجة بالتوازي عبر `asyncio.gather`، يساوي الزمن الكلي للتنفيذ المتوازي مجموع أطول مهمة في كل موجة، وهو دائماً أقل من أو يساوي الزمن التسلسلي:

$$T_{\text{parallel}} = \sum_{w=1}^{W} \max_{v \in \text{Wave}_w} t_v \;\le\; \sum_{v \in V} t_v$$

وفي مثال حادث الرياض (`5` عقد في `3` موجات: الموجة الأولى `420ms` و`360ms`، الثانية `280ms` و`250ms`، الثالثة `220ms`)، ينخفض الزمن الكلي من $1530\text{ ms}$ تسلسلياً إلى $420 + 280 + 220 = 920\text{ ms}$ متوازياً بتسريع قدره $1.66\times$ دون أي تغيير في النموذج اللغوي.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. توازي وهمي داخل الموجات** | زمن التنفيذ يساوي مجموع أزمنة المهام رغم تقسيمها لموجات | استدعاء المهام بحلقة `for` تسلسلية بدلاً من `asyncio.gather` | تنفيذ كل موجة عبر `asyncio.gather(..., return_exceptions=True)` وإثبات التداخل في الاختبارات عبر `asyncio.Barrier` |
| **2. مخطط بديل دائري يولّده النموذج** | تعليق المنسّق أو تكرار لا نهائي بعد فشل عقدة عليا | قبول `replacement_nodes` من النموذج دون إعادة التحقق الطوبولوجي | تمرير كل خطة بديلة عبر `topological_waves()` وإصدار `REPLAN_CYCLE_REJECTED` فور كشف دورة |
| **3. حلقة إعادة تخطيط لا نهائية** | استنزاف رصيد API عند تعطل كل المصادر الأولية والبديلة معاً | غياب سقف `max_replans` في الحافة الشرطية داخل `LangGraph` | تقييد التوجيه بشرط `replan_count < max_replans` وإغلاق التشغيل بحالة `REPLAN_EXHAUSTED` |
| **4. هلوسة التقارير بعد فشل مصدر علوي** | إخراج تقرير RCA بثقة عالية رغم فشل `fetch_logs` | تمرير مخرج خطأ أو قيمة فارغة للعقد اللاحقة بدلاً من تخطيها | فحص اعتماديات كل عقدة قبل الإطلاق ووسم العقد التابعة بالحالة `skipped_upstream_failed` |
| **5. كسر مخطط `strict: true` في الاستدعاء الحي** | خطأ `400 Bad Request` من OpenAI Responses API عند تفعيل المفتاح الحي | ترك حقول `default` أو غياب `additionalProperties: false` في الكائنات المتداخلة | تمرير `ReplanDecision.model_json_schema()` عبر `enforce_openai_strict_schema()` التكرارية |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) بوضعين صريحين عبر `build_runtime_mode_banner()`:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم متغيرات البيئة) لاستدعاء `OpenAI Responses API` بمخطط `strict: true` عند حدوث فشل يستوجب إعادة التخطيط.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل ([`examples/fixtures/recorded_replan_cassette.json`](examples/fixtures/recorded_replan_cassette.json)) عبر `respx` فوق `httpx` لإثبات التعافي عبر `fetch_backup_metrics`، ورفض الدورات المقترحة، وسقف `max_replans` دون اتصال شبكي.

```bash
# تشغيل المنسّق وتجربة الموجات وتمرير الفشل وإعادة التخطيط عبر LangGraph + respx VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/dag_planner_orchestrator.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_orchestration_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **المفاهيم والقرارات المعمارية (30 دقيقة):** إتقان **الفرز الطوبولوجي وفق خوارزمية Kahn** ومعادلة التسريع بالمسار الحرج وتصميم حالة `LangGraph StateGraph`.
2. **التشغيل التفاعلي في Colab (45 دقيقة):** تنفيذ [`notebook.ipynb`](notebook.ipynb) لمقارنة التنفيذ المتوازي عبر `asyncio.Barrier` وتتبع انتقال العقد في `LangGraph`.
3. **اختبار الأعطال وإعادة التخطيط (30 دقيقة):** فحص سيناريوهات `FAILED_WITH_PROPAGATION` و`COMPLETED_AFTER_REPLAN` و`REPLAN_CYCLE_REJECTED` و`REPLAN_EXHAUSTED`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [LangGraph — Overview](https://docs.langchain.com/oss/python/langgraph/overview) — نظرة معمارية على تنسيق الوكلاء ذوي الحالة وتدفقات العمل الدورية والشرطية.
- [LangGraph — Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) — التوثيق الرسمي لواجهة `StateGraph` والعقد والحواف الشرطية وإدارة الحالة.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — أنماط `Orchestrator-Workers` والتخطيط القابل للتركيب في الأنظمة الوكيلة.
- [OpenAI API — Structured Outputs Guide](https://developers.openai.com/api/docs/guides/structured-outputs) — فرض مخططات `JSON Schema` (`strict: true`) لقرارات إعادة التخطيط المهيكلة.
- [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — دليل استدعاء الأدوات وتنسيق الاستدعاءات المتوازية بدقة.
- [Python Documentation — `asyncio` Coroutines and Tasks](https://docs.python.org/3/library/asyncio-task.html) — التوثيق الرسمي لدالة `asyncio.gather` وحواجز التزامن (`asyncio.Barrier`).
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — تشغيل أشرطة `HTTP` مسجلة لاختبار مسارات إعادة التخطيط حتمياً.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — بناء رسوم حالة عملية وحواف شرطية للتنسيق وإعادة التوجيه في `LangGraph`.
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — ربط أدوات الوكلاء والاسترجاع تمهيداً لدمج خوادم `MCP` في المحطة التالية.

[المحطة السابقة: سير عمل مصغر لوكيل واحد](../../level-1-beginner/05-single-agent-mini-workflow/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: بروتوكول سياق النموذج MCP](../07-mcp-concepts-and-servers/README.md)
