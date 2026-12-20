[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي: المتوسط](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** الوكلاء الأذكياء (`Agentic AI`) · **المحطات:** `01`، `01b`، `02`، `03`، `04`، `05` (`6` محطات) · **المشروع الختامي:** [`project-single-agent-safe-tool`](project-single-agent-safe-tool/README.md)

يرسّخ هذا المستوى المبادئ الهندسية لبناء الوكلاء الأذكياء (`Agentic AI`): قياس المفاضلة الفعلية بين سير العمل الثابت والوكيل المستقل، تطبيق أنماط سير العمل الوكيلي المركّب الخمسة قبل اللجوء للاستقلالية المفتوحة، استدعاء الأدوات والدوال بمخططات `Pydantic v2` صارمة والتنفيذ المتوازي والتصحيح الذاتي، تصميم واجهات `FastAPI` محمية بمفاتيح عدم التكرار `Idempotency-Key` وتوليد مخططات الأدوات من `OpenAPI`، إدارة الحالة وبادئة الذاكرة المؤقتة `prefix_sha256` برموز `tiktoken` ورتابة `turn_id`، ثم بناء حلقة وكيل `ReAct` ثنائية الوضع محمية بكاشف دورات `SHA-256` وقواطع الخطوات والتكلفة، وانتهاءً بمشروع ختامي معياري (`safe_agent_pkg`) وبوابة تقييم ذهبية من `14` حالة ثنائية اللغة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [الفرق بين الوكيل وسير العمل الثابت — **Agent vs workflow**](01-agent-vs-workflow/README.md) | Colab Notebook | [`agent_vs_workflow.py`](01-agent-vs-workflow/examples/agent_vs_workflow.py) |
| **01b** | [سير العمل الوكيلي المركب — **Composable agentic workflows**](01b-composable-agentic-workflows/README.md) | Colab Notebook | [`composable_workflows.py`](01b-composable-agentic-workflows/examples/composable_workflows.py) |
| **02** | [استدعاء الأدوات والدوال (Tool Calling) — **Tool/function calling**](02-tool-function-calling/README.md) | Colab Notebook | [`tool_calling_dispatcher.py`](02-tool-function-calling/examples/tool_calling_dispatcher.py) |
| **03** | [واجهات البرمجة ومخططات JSON للأدوات — **APIs and JSON schemas**](03-apis-and-json-schemas/README.md) | Colab Notebook | [`api_schema_validator.py`](03-apis-and-json-schemas/examples/api_schema_validator.py) |
| **04** | [إدارة الحالة والسياق — **State and context management**](04-state-and-context-management/README.md) | Colab Notebook | [`state_context_manager.py`](04-state-and-context-management/examples/state_context_manager.py) |
| **05** | [سير عمل مصغر لوكيل واحد — **Single-agent mini workflow**](05-single-agent-mini-workflow/README.md) | Colab Notebook | [`single_agent_react.py`](05-single-agent-mini-workflow/examples/single_agent_react.py) |
| **المشروع** | [**مشروع المستوى: وكيل واحد مزود بأداة آمنة — Single agent with one safe tool**](project-single-agent-safe-tool/README.md) | Capstone Project | [`starter/safe_agent_pkg/`](project-single-agent-safe-tool/starter/safe_agent_pkg/) · [`starter/safe_tool_agent.py`](project-single-agent-safe-tool/starter/safe_tool_agent.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-agent-vs-workflow/README.md)
