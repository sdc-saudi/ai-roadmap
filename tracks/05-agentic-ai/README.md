<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 05 — الوكلاء الأذكياء | Agentic AI

> تصميم وبناء الوكلاء الأذكياء من استدعاء الأدوات وواجهات MCP والموافقة البشرية إلى تنسيق الوكلاء المتعددين والحوكمة الإنتاجية.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + APIs + AI Engineering (Track 01)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `22` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + APIs + AI Engineering (Track 01)"] --> L1["المستوى 1: المستوى المبتدئ (6 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (6 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [الفرق بين الوكيل وسير العمل الثابت — **Agent vs workflow**](level-1-beginner/01-agent-vs-workflow/README.md) | Colab Notebook | 105د | [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenAI Platform — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/01-agent-vs-workflow/notebook.ipynb) | ✅ Verified Lab (T1) |
| 01b | [سير العمل الوكيلي المركب — **Composable agentic workflows**](level-1-beginner/01b-composable-agentic-workflows/README.md) | Colab Notebook | 135د | [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenAI Platform — Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [HTTPX — Async HTTP Client Documentation](https://www.python-httpx.org/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/01b-composable-agentic-workflows/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [استدعاء الأدوات والدوال (Tool Calling) — **Tool/function calling**](level-1-beginner/02-tool-function-calling/README.md) | Colab Notebook | 120د | [OpenAI Platform — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) · [Claude Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) · [Hugging Face smolagents — Intro to Agents & CodeAct](https://huggingface.co/docs/smolagents/en/conceptual_guides/intro_agents) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/02-tool-function-calling/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [واجهات البرمجة ومخططات JSON للأدوات — **APIs and JSON schemas**](level-1-beginner/03-apis-and-json-schemas/README.md) | Colab Notebook | 105د | [FastAPI — Official Documentation](https://fastapi.tiangolo.com/) · [Understanding JSON Schema](https://json-schema.org/understanding-json-schema/) · [IETF Draft — The Idempotency-Key HTTP Header Field](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/03-apis-and-json-schemas/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [إدارة الحالة والسياق — **State and context management**](level-1-beginner/04-state-and-context-management/README.md) | Colab Notebook | 105د | [Claude Docs — Context Windows](https://platform.claude.com/docs/en/build-with-claude/context-windows) · [Claude Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) · [OpenAI API — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) · [Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/04-state-and-context-management/notebook.ipynb) | ✅ Verified Lab (T1) |
| 05 | [سير عمل مصغر لوكيل واحد — **Single-agent mini workflow**](level-1-beginner/05-single-agent-mini-workflow/README.md) | Colab Notebook | 135د | [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenAI Agents SDK — Python Docs](https://openai.github.io/openai-agents-python/) · [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/05-single-agent-mini-workflow/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [وكيل واحد مزود بأداة آمنة — **Single agent with one safe tool**](level-1-beginner/project-single-agent-safe-tool/README.md) (`8س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [Oracle Agentic AI Foundations Associate](https://mylearn.oracle.com/ou/exam-unproctored/agentic-ai-foundations-associate-1z0-1157-26/163239/273973) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [التخطيط والتنسيق (Planning & Orchestration) — **Planning and orchestration**](level-2-intermediate/06-planning-and-orchestration/README.md) | Colab Notebook | 135د | [LangGraph — Overview & Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenAI API — Structured Outputs Guide](https://developers.openai.com/api/docs/guides/structured-outputs) · [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/06-planning-and-orchestration/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07 | [بروتوكول سياق النموذج (MCP): بناء الخوادم الآمنة عبر FastMCP والنقل القياسي — **MCP concepts and servers**](level-2-intermediate/07-mcp-concepts-and-servers/README.md) | Colab Notebook | 180د | [Model Context Protocol (MCP) — Official Specification](https://modelcontextprotocol.io/specification) · [Official MCP Python SDK (FastMCP & ClientSession)](https://github.com/modelcontextprotocol/python-sdk) · [OWASP LLM01:2025 — Prompt Injection & Indirect Tool Attacks](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/07-mcp-concepts-and-servers/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07b | [وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة (CodeAct & MicroVM Sandboxes) — **Code-execution agents and microVM sandboxes**](level-2-intermediate/07b-code-execution-agents-and-microvm-sandboxes/README.md) | Colab Notebook | 150د | [Hugging Face smolagents — Secure Code Execution](https://huggingface.co/docs/smolagents/en/tutorials/secure_code_execution) · [CodeAct Paper — Executable Code Actions Elicit Better LLM Agents (ICML 2024)](https://arxiv.org/abs/2402.01030) · [Docker Engine Security & Hardening](https://docs.docker.com/engine/security/) · [E2B — Secure Sandboxes for AI Agents](https://docs.e2b.dev) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/07b-code-execution-agents-and-microvm-sandboxes/notebook.ipynb) | ✅ Verified Lab (T1) |
| 08 | [الذاكرة والاسترجاع للوكلاء — **Memory and retrieval**](level-2-intermediate/08-memory-and-retrieval/README.md) | Colab Notebook | 120د | [Qdrant — Vector Search Documentation](https://qdrant.tech/documentation/) · [Qdrant — Multi-Tenancy Isolation](https://qdrant.tech/documentation/manage-data/multitenancy/) · [Anthropic — Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/08-memory-and-retrieval/notebook.ipynb) | ✅ Verified Lab (T1) |
| 09 | [الموافقات البشرية داخل الحلقة (HITL) — **Human-in-the-loop approvals**](level-2-intermediate/09-human-in-the-loop-approvals/README.md) | Colab Notebook | 120د | [LangGraph — Human-in-the-Loop Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [LangGraph — Checkpointers & Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) · [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/09-human-in-the-loop-approvals/notebook.ipynb) | ✅ Verified Lab (T1) |
| 10 | [حالات اختبار الوكلاء — **Agent test cases**](level-2-intermediate/10-agent-test-cases/README.md) | Colab Notebook | 135د | [Anthropic — Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) · [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [tau-bench Paper (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) · [Promptfoo — Open-Source Agent Evaluation Docs](https://www.promptfoo.dev/docs/intro/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/10-agent-test-cases/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المتوسط:** [وكيل يدعم MCP مع خطوة موافقة بشرية — **MCP-enabled agent with approval step**](level-2-intermediate/project-mcp-enabled-agent-approval/README.md) (`12س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [GitHub Copilot (GH-300)](https://learn.microsoft.com/en-us/credentials/certifications/github-copilot/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [تنسيق الوكلاء المتعددين — **Multi-agent coordination**](level-3-advanced/11-multi-agent-coordination/README.md) | Colab Notebook | 150د | [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenAI Agents SDK — Python Docs](https://openai.github.io/openai-agents-python/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/11-multi-agent-coordination/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 12 | [الوكلاء طويلو التشغيل والتعافي من الأخطاء — **Long-running agents and recovery**](level-3-advanced/12-long-running-agents-and-recovery/README.md) | Colab Notebook | 150د | [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [MCP Official Python SDK (GitHub)](https://github.com/modelcontextprotocol/python-sdk) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/12-long-running-agents-and-recovery/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 13 | [تقييم وتتبع مسارات الوكلاء — **Agent evaluation and tracing**](level-3-advanced/13-agent-evaluation-and-tracing/README.md) | Colab Notebook | 135د | [OpenTelemetry — Traces Concept](https://opentelemetry.io/docs/concepts/signals/traces/) · [Arize Phoenix — Agent Tracing & Evaluation Docs](https://arize.com/docs/phoenix) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/13-agent-evaluation-and-tracing/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 14 | [حقن الأوامر وأمن الأدوات — **Prompt injection and tool security**](level-3-advanced/14-prompt-injection-and-tool-security/README.md) | Colab Notebook | 150د | [OWASP LLM01 — Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/14-prompt-injection-and-tool-security/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 15 | [ميزانيات التكلفة وزمن الاستجابة — **Cost and latency budgets**](level-3-advanced/15-cost-and-latency-budgets/README.md) | Colab Notebook | 105د | [OpenAI Platform — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) · [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions-genai) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/15-cost-and-latency-budgets/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [سير عمل متعدد الوكلاء مع تتبع واختبارات — **Multi-agent workflow with tracing and tests**](level-3-advanced/project-multi-agent-workflow-tracing-tests/README.md) (`12.5س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [GitHub Agentic AI Developer (GH-600)](https://learn.microsoft.com/en-us/training/courses/gh-600t00) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [التنسيق الإنتاجي الموثوق — **Reliable production orchestration**](level-4-professional/16-reliable-production-orchestration/README.md) | Colab Notebook | 135د | [Martin Fowler — CircuitBreaker Pattern](https://martinfowler.com/bliki/CircuitBreaker.html) · [Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/16-reliable-production-orchestration/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 17 | [الصلاحيات والعزل الأمني (Sandboxing) — **Permissions and sandboxing**](level-4-professional/17-permissions-and-sandboxing/README.md) | Colab Notebook | 165د | [OWASP LLM Top 10 — Excessive Agency](https://genai.owasp.org/llm-top-10/) · [MCP Official Python SDK (GitHub)](https://github.com/modelcontextprotocol/python-sdk) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/17-permissions-and-sandboxing/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 18 | [المراقبة والتعامل مع الحوادث — **Observability and incident handling**](level-4-professional/18-observability-and-incident-handling/README.md) | Colab Notebook | 135د | [Google SRE Book — Managing Incidents](https://sre.google/sre-book/managing-incidents/) · [Langfuse — Open-Source Agent Observability Docs](https://langfuse.com/docs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/18-observability-and-incident-handling/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [الحوكمة وسجلات التدقيق (Audit Trails) — **Governance and audit trails**](level-4-professional/19-governance-and-audit-trails/README.md) | Case Study Worksheet | 105د | [NIST AI Resource Center (AIRC) — AI RMF](https://airc.nist.gov/) · [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) | Worksheet | 🔧 قيد الترقية (T2) |
| 20 | [منتج وكيل ذكي متكامل — **End-to-end agent product**](level-4-professional/20-end-to-end-agent-product/README.md) | Colab Notebook | 210د | [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions-genai) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/20-end-to-end-agent-product/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [وكيل إنتاجي محكوم مع سجلات تدقيق — **Governed production agent with audit logs**](level-4-professional/project-governed-production-agent-audit-logs/README.md) (`17.5س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Professional: Agentic AI (NCP-AAI)](https://www.nvidia.com/en-us/learn/certification/agentic-ai-professional/) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
