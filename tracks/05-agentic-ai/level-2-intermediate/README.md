[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المبتدئ](../level-1-beginner/README.md) · [المستوى التالي: المتقدم](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** الوكلاء الأذكياء (`Agentic AI`) · **المحطات:** `06`، `07`، `07b`، `08`، `09`، `10` (`6` محطات) · **المشروع الختامي:** [`project-mcp-enabled-agent-approval`](project-mcp-enabled-agent-approval/README.md)

ينتقل هذا المستوى من الوكيل المفرد إلى بناء **وكلاء مترابطين وقابلين للاختبار والتحكم الإنتاجي**: التخطيط الطوبولوجي بالرسوم البيانية (`DAG`) و`LangGraph`، وبروتوكول `MCP` الآمن عبر `FastMCP` والنقل القياسي، ووكلاء تنفيذ الشيفرة (`CodeAct` / `smolagents`) وصناديق العزل الدقيقة، والذاكرة العرضية والدلالية والإجرائية مع عزل المستأجرين، وبوابات الموافقة البشرية الدائمة (`HITL` فوق `SQLite` و`LangGraph`)، وحالات اختبار مسار الوكلاء وموثوقية `pass@k` مقابل `pass^k`، وانتهاءً بمشروع ختامي معياري (`mcp_hitl_pkg`) يشغّل خادم `FastMCP` حقيقياً عبر `stdio` محمياً بتثبيت `SHA-256` وبوابة `SQLite HITL`.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [التخطيط والتنسيق (Planning & Orchestration) — **Planning and orchestration**](06-planning-and-orchestration/README.md) | Colab Notebook | [`dag_planner_orchestrator.py`](06-planning-and-orchestration/examples/dag_planner_orchestrator.py) |
| **07** | [بروتوكول سياق النموذج (MCP): بناء الخوادم الآمنة عبر FastMCP والنقل القياسي — **MCP concepts and servers**](07-mcp-concepts-and-servers/README.md) | Colab Notebook | [`mcp_ops_server.py`](07-mcp-concepts-and-servers/examples/mcp_ops_server.py) |
| **07b** | [وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة (CodeAct & MicroVM Sandboxes) — **Code-execution agents and microVM sandboxes**](07b-code-execution-agents-and-microvm-sandboxes/README.md) | Colab Notebook | [`codeact_sandbox_lab.py`](07b-code-execution-agents-and-microvm-sandboxes/examples/codeact_sandbox_lab.py) |
| **08** | [الذاكرة والاسترجاع للوكلاء — **Memory and retrieval**](08-memory-and-retrieval/README.md) | Colab Notebook | [`agent_memory_store.py`](08-memory-and-retrieval/examples/agent_memory_store.py) |
| **09** | [الموافقات البشرية داخل الحلقة (HITL) — **Human-in-the-loop approvals**](09-human-in-the-loop-approvals/README.md) | Colab Notebook | [`hitl_approval_gate.py`](09-human-in-the-loop-approvals/examples/hitl_approval_gate.py) |
| **10** | [حالات اختبار الوكلاء — **Agent test cases**](10-agent-test-cases/README.md) | Colab Notebook | [`agent_test_suite.py`](10-agent-test-cases/examples/agent_test_suite.py) |
| **المشروع** | [**مشروع المستوى: وكيل يدعم MCP مع خطوة موافقة بشرية — MCP-enabled agent with approval step**](project-mcp-enabled-agent-approval/README.md) | Capstone Project | [`starter/mcp_hitl_pkg/`](project-mcp-enabled-agent-approval/starter/mcp_hitl_pkg/) · [`starter/mcp_hitl_agent.py`](project-mcp-enabled-agent-approval/starter/mcp_hitl_agent.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-planning-and-orchestration/README.md)
