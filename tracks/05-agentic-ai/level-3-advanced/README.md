[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المتوسط](../level-2-intermediate/README.md) · [المستوى التالي: الاحترافي](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** الوكلاء الأذكياء (`Agentic AI`) · **المحطات:** `11` – `15` · **المشروع الختامي:** [`project-multi-agent-workflow-tracing-tests`](project-multi-agent-workflow-tracing-tests/README.md)

ينقل هذا المستوى بناء الوكلاء إلى هندسة الأنظمة الإنتاجية المركبة والمحصّنة: مقارنة الوكيل المفرد المحكم مقابل تنسيق الوكلاء المتعددين عبر `LangGraph` وعقود `A2A` وقياس تضخم الرموز عبر `tiktoken`، وبناء التنفيذ المتين فوق `SQLite WAL` بآليات الإيجار ورموز التسوير وصندوق الإرسال المعاملاتي (`Transactional Outbox`)، والتتبع الشجري القياسي عبر `OpenTelemetry` وحساب زمن المسار الحرج عبر الأدوات المتوازية مع حجب البيانات الحساسة، والدفاع متعدد الطبقات ضد حقن الأوامر غير المباشر عبر تتبع التلوث التلقائي وعزل النموذجين (`Dual-LLM / CaMeL`)، وضبط ميزانيات التكلفة وزمن الاستجابة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **11** | [تنسيق الوكلاء المتعددين — **Multi-agent coordination**](11-multi-agent-coordination/README.md) | Colab Notebook | [`multi_agent_supervisor.py`](11-multi-agent-coordination/examples/multi_agent_supervisor.py) |
| **12** | [الوكلاء طويلو التشغيل والتعافي من الأخطاء — **Long-running agents and recovery**](12-long-running-agents-and-recovery/README.md) | Colab Notebook | [`durable_checkpoint_runner.py`](12-long-running-agents-and-recovery/examples/durable_checkpoint_runner.py) |
| **13** | [تقييم وتتبع مسارات الوكلاء — **Agent evaluation and tracing**](13-agent-evaluation-and-tracing/README.md) | Colab Notebook | [`agent_tracer_evaluator.py`](13-agent-evaluation-and-tracing/examples/agent_tracer_evaluator.py) |
| **14** | [حقن الأوامر وأمن الأدوات — **Prompt injection and tool security**](14-prompt-injection-and-tool-security/README.md) | Colab Notebook | [`injection_tool_firewall.py`](14-prompt-injection-and-tool-security/examples/injection_tool_firewall.py) |
| **15** | [ميزانيات التكلفة وزمن الاستجابة — **Cost and latency budgets**](15-cost-and-latency-budgets/README.md) | Colab Notebook | [`budget_controller.py`](15-cost-and-latency-budgets/examples/budget_controller.py) |
| **المشروع** | [**مشروع المستوى: سير عمل متعدد الوكلاء مع تتبع واختبارات — Multi-agent workflow with tracing and tests**](project-multi-agent-workflow-tracing-tests/README.md) | Capstone Project | [`starter/multi_agent_system.py`](project-multi-agent-workflow-tracing-tests/starter/multi_agent_system.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 11](11-multi-agent-coordination/README.md)
