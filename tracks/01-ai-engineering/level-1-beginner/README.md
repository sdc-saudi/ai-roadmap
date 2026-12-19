[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي: المتوسط](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المحطات:** `01`، `02`، `03`، `03b`، `04` (`5` محطات معتمدة `Tier 1`) · **المشروع الختامي:** [`project-ai-assistant-structured-output`](project-ai-assistant-structured-output/README.md)

يرسّخ هذا المستوى الأساس الهندسي لبناء تطبيقات النماذج اللغوية الكبيرة (`LLMs`) بمنهجية **التقييم أولاً (`Eval-First`)**: تصميم دورة حياة النظام والمحوّلات المعيارية، قياس الرموز الفعلية (`tiktoken`) وتكلفة التخزين المؤقت للموجه، فرض المخرجات المهيكلة بصيغة `Pydantic v2` صارمة، بناء مجموعات تقييم ذهبية وبوابات منع التراجع (`03b`) قبل التوسع، ثم تقديم بث `FastAPI SSE` متجاوب (`TTFT` / `ITL`) محمي بإعادة المحاولة وقاطع الدائرة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [أنظمة الذكاء الاصطناعي ودورة حياتها — **AI systems & lifecycle**](01-ai-systems-and-lifecycle/README.md) | Colab Notebook | [`ai_lifecycle_simulator.py`](01-ai-systems-and-lifecycle/examples/ai_lifecycle_simulator.py) |
| **02** | [واجهات النماذج والرموز والسياق — **Model APIs, tokens & context**](02-model-apis-tokens-and-context/README.md) | Colab Notebook | [`token_budget_manager.py`](02-model-apis-tokens-and-context/examples/token_budget_manager.py) |
| **03** | [هندسة الأوامر والمخرجات المهيكلة — **Prompt design & structured output**](03-prompt-design-and-structured-output/README.md) | Colab Notebook | [`structured_extractor.py`](03-prompt-design-and-structured-output/examples/structured_extractor.py) |
| **03b** | [مجموعات التقييم واختبارات التراجع — **Evaluation datasets and regression**](03b-evaluation-datasets-and-regression/README.md) | Colab Notebook | [`rag_eval_harness.py`](03b-evaluation-datasets-and-regression/examples/rag_eval_harness.py) |
| **04** | [تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء — **AI UX and error handling**](04-ai-ux-and-error-handling/README.md) | Colab Notebook | [`resilient_ai_ux.py`](04-ai-ux-and-error-handling/examples/resilient_ai_ux.py) |
| **المشروع** | [**مشروع المستوى: مساعد ذكي بمخرجات مهيكلة — AI assistant with structured output**](project-ai-assistant-structured-output/README.md) | Capstone Project | [`starter/assistant_pkg/cli.py`](project-ai-assistant-structured-output/starter/assistant_pkg/cli.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-ai-systems-and-lifecycle/README.md)
