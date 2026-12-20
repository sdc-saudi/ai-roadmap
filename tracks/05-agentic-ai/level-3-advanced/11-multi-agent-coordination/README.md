[المحطة السابقة: حالات اختبار الوكلاء](../../level-2-intermediate/10-agent-test-cases/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الوكلاء طويلو التشغيل والتعافي من الأخطاء](../12-long-running-agents-and-recovery/README.md)

# المحطة 11 — تنسيق الوكلاء المتعددين (`Multi-Agent Coordination`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/11-multi-agent-coordination/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` الحدود المعمارية ومعادلات الانحراف السياقي وتضخم الرموز + `50 د` بناء رسم `LangGraph StateGraph` وعقود التسليم المهيكلة و`A2A` + `35 د` تشغيل المقارنة المعيارية عبر `tiktoken` و`respx` في Colab + `30 د` واجب `assignment.md` وبوابة `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط (`MCP + HITL`)](../../level-2-intermediate/project-mcp-enabled-agent-approval/README.md) · [حالات اختبار الوكلاء (`10`)](../../level-2-intermediate/10-agent-test-cases/README.md) · [واجهات API ومخططات JSON (`03`)](../../level-1-beginner/03-apis-and-json-schemas/README.md) |
| **الحزم الفعلية** | `langgraph`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `tiktoken>=0.8`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) · [`examples/fixtures/recorded_multi_agent_cassette.json`](examples/fixtures/recorded_multi_agent_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_multi_agent_checkpoint.py`](tests/test_multi_agent_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

أكبر خطأ شائع عند الانتقال إلى الأنظمة المتقدمة هو افتراض أن تقسيم أي مهمة على عدة وكلاء سيرفع الجودة تلقائياً. في الإنتاج الفعلي، كل تسليم (`Handoff`) بين وكيلين يدفع ضريبتين ملموستين: **تضخم استهلاك الرموز (`Token Amplification`)** بمقدار يتراوح بين `1.8x` و`4x` بسبب تكرار تعليمات النظام وسياق المهمة في كل عقدة، و**انجراف فقدان السياق (`Context-Loss Drift`)** عندما تُمرَّر المخرجات على هيئة نص نثري حر يختصر الأرقام والشروط الحرجة مثل نسب ضريبة القيمة المضافة أو مهل الإشعار التنظيمي.

لهذا السبب يبدأ القرار الهندسي الصحيح بقاعدة واضحة: **الوكيل الواحد المزوَّد بأدوات مصممة جيداً (`Single Agent + Well-Designed Tools`) هو الخيار الافتراضي دائماً**، ولا ننتقل إلى معمارية متعددة الوكلاء إلا عندما تثبت التجربة المقاسة وجود عزل واضح في المصادر أو حاجة حقيقية لمُقيِّم مستقل (`Evaluator-Optimizer`) يحقّق مكسب دقة ملموساً ($\Delta\text{Acc} \ge +0.10$) يبرّر التكلفة الإضافية للرموز.

يطبّق المختبر العملي في هذه المحطة معياراً ثنائي الوضع (`Dual-Mode`) عبر `httpx` و`respx` VCR يقارن مباشرةً بين:

1. **الوكيل الواحد المرجعي (`Well-Tooled Single Agent`):** ينفّذ الأدوات المصرَّح بها (`lookup_policy` و`lookup_metrics`) بمخططات `OpenAI strict: true` في مسار واحد منخفض الرموز.
2. **رسم `LangGraph StateGraph` حقيقي (`Orchestrator-Workers + Evaluator-Optimizer`):** يفصل بين المنسّق (`Orchestrator`)، وباحث الأدلة (`EvidenceResearchWorker`)، وكاتب التقرير (`ComplianceSynthesizerWorker`)، والمدقّق المستقل (`StrictAuditEvaluator`) مع توجيه شرطي (`add_conditional_edges`) وسقف جولات صارم (`max_rounds`) وتصعيد حتمي (`escalated_max_rounds`).
3. **عقود تسليم مهيكلة عبر `Pydantic` v2 ووعي ببروتوكول `A2A` (`Agent2Agent`):** مقارنة مباشرة بين تمرير حزمة `HandoffPacket` المهيكلة (`evidence_facts` + `constraints` بضياع صفري) مقابل التسليم النثري غير المهيكل (`unstructured_prose`)، مع تمثيل حدود الوكلاء ببطاقات `AgentCard` وعقود التفويض `TaskDelegationContract` المتوافقة مع مبادئ `A2A`.
4. **قياس دقيق بالرموز عبر `tiktoken` (`cl100k_base`):** رصد فعلي لكل استدعاء HTTP في مهام ثنائية اللغة (العربية والإنجليزية) لحساب عامل تضخم الرموز $\alpha_{\text{tok}}$ ومكسب الدقة $\Delta\text{Acc}$ وانجراف فقدان السياق $D_{\text{ctx}}$.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد التصميم | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **نقطة البداية المعمارية** | **وكيل واحد + أدوات محكمة (`Single Agent`)** حتى يثبت التقييم عجزه في مهام متعددة المصادر | `Orchestrator-Workers + Evaluator-Optimizer` عبر `LangGraph StateGraph` عندما يثبت المعيار $\Delta\text{Acc} \ge +0.10$ | بناء شبكة من `5` وكلاء لمهمة استعلام واحدة يمكن حلّها باستدعاء أداة واحد |
| **بروتوكول التسليم الداخلي** | حزم `Pydantic` v2 مهيكلة (`HandoffPacket` مع `EvidenceFact` و`constraints`) + مخططات `OpenAI strict: true` | تمرير معرّف حالة مشترك (`TypedDict` / `Artifact URI`) للأجسام الضخمة | تمرير ملخصات نثرية حرة بين الوكلاء تفقد الأرقام والشروط الحرجة |
| **التكامل عبر حدود الفرق والخدمات** | بطاقات قدرات `AgentCard` وعقود `TaskDelegationContract` وفق بروتوكول **`A2A` (`Agent2Agent`)** مع `MCP` للأدوات | واجهة `HTTP/JSON` داخلية مؤقتة عندما تكون كل الوكلاء ضمن خدمة واحدة | ربط الوكلاء المتعددة بملفات مشتركة غير مهيكلة أو نداءات `exec()` غير مقيدة |
| **ضبط حلقات المراجعة** | توجيه شرطي في `LangGraph` مع سقف صارم (`max_rounds <= 3`) وتصعيد حتمي (`escalated_max_rounds`) | إضافة بوابة موافقة بشرية (`HITL`) قبل التصعيد في المهام القانونية والمالية | محادثات مفتوحة بين المولّد والمراجع بلا سقف جولات أو ميزانية رموز |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم معمارية الوكلاء المتعددين للمهام الخطّية البسيطة، أو استعلامات قاعدة معرفية واحدة، أو المهام الحساسة للزمن (`< 1.5s p95`) حيث تتضاعف الكلفة والكمون دون مكسب دقة فعلي؛ فكما يُظهر معيار المهمة `t1_simple_sla_lookup` في هذا المختبر، يحقّق الوكيل الواحد دقة `1.00` بنصف الرموز تقريباً ($\alpha_{\text{tok}} \approx 1.77\times$ مع $\Delta\text{Acc} = 0.00$). كما لا تطبّق بروتوكول `A2A` الشبكي الكامل داخل تطبيق أحادي صغير يكفي فيه رسم `StateGraph` محلي داخل العملية نفسها.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    TASK["TaskBenchmarkCase<br/>(Arabic & English)"] --> ORCH["orchestrator<br/>(A2A AgentCard + Contract)"]
    ORCH -->|"HandoffPacket (structured)"| RES["researcher<br/>(lookup_policy + lookup_metrics)"]
    RES -->|"EvidenceFact[] + Constraints"| SYN["synthesizer<br/>(DeliverableDraft)"]
    SYN --> EVAL["evaluator<br/>(StrictAuditEvaluator)"]
    EVAL -->|"approved == True"| DONE["END (status=approved)"]
    EVAL -->|"approved == False & round < max_rounds"| SYN
    EVAL -->|"approved == False & round == max_rounds"| ESC["escalate<br/>(escalated_max_rounds)"]
    ESC --> ENDESC["END (Human Review)"]
```

### المعادلات الحاكمة لجدوى التنسيق متعدد الوكلاء

للحكم الهندسي الكمي على قرار الانتقال من الوكيل الواحد إلى الوكلاء المتعددين، نستخدم ثلاث معادلات مقاسة مباشرةً عبر `tiktoken` (`cl100k_base`) ومجموعة الحقائق المرجعية $F_{\text{source}}$:

1. **انجراف فقدان السياق (`Context-Loss Drift`):** يقيس نسبة الحقائق الحرجة المفقودة أثناء التسليم بين الوكلاء:

$$D_{\text{ctx}} = 1 - \frac{|F_{\text{preserved}}|}{|F_{\text{source}}|}$$

حيث يحافظ التسليم المهيكل (`HandoffPacket` في وضع `structured`) على $D_{\text{ctx}} = 0.00$، بينما يرتفع الانجراف في التسليم النثري (`unstructured_prose`) إلى $D_{\text{ctx}} \in [0.67, 0.75]$ بسبب اختصار الأرقام والشروط.

2. **عامل تضخم الرموز (`Token Amplification Factor`):** يقيس الكلفة التراكمية للرموز في النظام متعدد الوكلاء مقارنةً بالوكيل الواحد:

$$\alpha_{\text{tok}} = \frac{T_{\text{multi}}}{T_{\text{single}}}$$

حيث يجمع $T = T_{\text{prompt}} + T_{\text{completion}}$ جميع جولات `httpx` المقاسة بمشفّر `cl100k_base`.

3. **مكسب الدقة الصافي وبوابة القرار (`Accuracy Gain & Promotion Gate`):**

$$\Delta\text{Acc} = \text{Acc}_{\text{multi}} - \text{Acc}_{\text{single}}$$

ولا نعتمد المعمارية متعددة الوكلاء إلا إذا تحقّق التوازن بين المكسب والكلفة:

$$\Delta\text{Acc} \ge \Delta_{\min} \quad \text{مع} \quad \alpha_{\text{tok}} \le \alpha_{\max}$$

في معيارنا المرجعي، نرى الفرق العملي مباشرةً: في مهمة `t1_simple_sla_lookup` البسيطة يكون $\Delta\text{Acc} = 0.00$ مع $\alpha_{\text{tok}} = 1.77\times$ فيفوز **الوكيل الواحد**؛ أما في مهمة `t2_zatca_vat_compliance_ar` متعددة المصادر فيكتشف المُقيِّم غياب `clearance_window_sec=5` في الجولة الأولى ويُصلحه في الجولة الثانية، محققاً $\Delta\text{Acc} = +0.27$ مع $D_{\text{ctx}} = 0.00$.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التتبع | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انجراف فقدان السياق (`Context-Loss Drift`)** | اختفاء نسب ضريبية أو مهل رقمية بين الباحث وكاتب التقرير ($D_{\text{ctx}} > 0.50$) | تمرير ملخص نثري حر بدلاً من حقائق مهيكلة | إلزام التسليم عبر `HandoffPacket` بحقل `evidence_facts: tuple[EvidenceFact, ...]` والتحقق من الحقول المطلوبة |
| **2. تضخم الرموز بلا عائد (`Unjustified Token Amplification`)** | فاتورة الرموز تتضاعف `2x-4x` مع بقاء $\Delta\text{Acc} \approx 0$ | استخدام رسم متعدد الوكلاء لمهام بسيطة يحلّها وكيل واحد | تشغيل مقارنة معيارية `Single vs Multi` قبل الإطلاق وتوجيه المهام البسيطة للوكيل الواحد |
| **3. حلقة مراجعة لا نهائية (`Evaluator Ping-Pong`)** | استمرار التبادل بين `synthesizer` و`evaluator` حتى نفاد الحصة | غياب سقف جولات صريح أو خلل في شرط التوجيه | فرض `max_rounds` داخل حالة `LangGraph` مع عقدة `escalate` تُنهي الرسم بحالة `escalated_max_rounds` |
| **4. غموض حدود الصلاحية بين الوكلاء** | وكيل التلخيص يستدعي أدوات غير مخوّل بها أو يكرر عمل الباحث | غياب بطاقات قدرات وعقود تفويض صريحة | تعريف `AgentCard` و`TaskDelegationContract` (متوافق مع `A2A`) وحصر الأدوات `allow_tools=True` بالباحث فقط |
| **5. تسرب أسرار وهويات داخل حزم التسليم** | ظهور هوية وطنية أو مفاتيح `sk-proj-`/`sk-ant-`/`ghp_`/`hf_` في سجل الحزم | تمرير مدخلات المستخدم الخام دون حجب حدودي آمن | تطبيق `redact_sensitive_pii()` في عقدة `orchestrator` بحدود hex آمنة تحفظ بصمات `SHA-256` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) مقارنة ثنائية الوضع عبر `httpx` و`respx` (باستخدام الشريط المسجّل [`examples/fixtures/recorded_multi_agent_cassette.json`](examples/fixtures/recorded_multi_agent_cassette.json) محلياً، أو الاتصال الحي عبر OpenAI Responses API عند ضبط `OPENAI_API_KEY` في أسرار Colab أو البيئة) مع رسم `LangGraph StateGraph` وقياس `tiktoken`.

```bash
# تشغيل المقارنة المعيارية بين الوكيل الواحد والوكلاء المتعددين
PYTHONDONTWRITEBYTECODE=1 python3 examples/multi_agent_supervisor.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_multi_agent_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **الحدود المعمارية ومعادلات الجدوى (35 دقيقة):** فهم متى يكفي الوكيل الواحد، وكيف نحسب $D_{\text{ctx}}$ و$\alpha_{\text{tok}}$ و$\Delta\text{Acc}$، وما دور بروتوكول `A2A`.
2. **تشريح رسم `LangGraph StateGraph` وعقود التسليم (50 دقيقة):** تتبع العقد الأربع (`orchestrator`، `researcher`، `synthesizer`، `evaluator`) وعقدة التصعيد `escalate` وبنية `HandoffPacket`.
3. **التجارب التفاعلية في Colab (35 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لمقارنة التسليم المهيكل ضد النثري وفحص تضخم الرموز ومخططات `OpenAI strict: true`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال خلية `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المرجع التأسيسي للتمييز بين الوكيل الواحد وأنماط `Orchestrator-Workers` و`Evaluator-Optimizer`.
- [LangGraph Docs — Workflows and Agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — التوثيق الرسمي لبناء رسوم `StateGraph` والتوجيه الشرطي وحلقات التحسين المقيّدة.
- [OpenAI Agents SDK — Handoffs](https://openai.github.io/openai-agents-python/handoffs/) — أنماط التسليم المهيكل وتقييد السياق المنقول بين الوكلاء المتخصصين.
- [Agent2Agent (A2A) Protocol Specification](https://a2a-protocol.org/latest/) — المواصفة الرسمية لبروتوكول `A2A` وبطاقات الوكلاء `AgentCard` للتشغيل البيني بين الوكلاء.
- [A2A Project Repository (GitHub)](https://github.com/a2aproject/A2A) — المستودع الرسمي لمشروع `A2A` ومخططات تبادل المهام بين الأنظمة المستقلة.
- [tiktoken — Official Repository (GitHub)](https://github.com/openai/tiktoken) — حساب الرموز الدقيق بمشفّر `cl100k_base` لقياس تضخم الرموز بموضوعية.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — تشغيل أشرطة VCR متعددة الجولات عبر `httpx` في اختبارات CI الحتمية.

### شروحات مرئية منتقاة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — بناء رسوم `LangGraph` وإدارة الحالة والتوجيه الشرطي بين عدة وكلاء متخصصين.
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — بناء خوادم أدوات معيارية وتكاملها ضمن منظومات الوكلاء المتقدمين.

[المحطة السابقة: حالات اختبار الوكلاء](../../level-2-intermediate/10-agent-test-cases/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الوكلاء طويلو التشغيل والتعافي من الأخطاء](../12-long-running-agents-and-recovery/README.md)
