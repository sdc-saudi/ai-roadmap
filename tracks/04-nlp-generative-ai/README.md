<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 04 — اللغة والذكاء التوليدي | NLP & Generative AI

> معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة من التقطيع والتمثيلات النصية إلى RAG والضبط الدقيق بتقنية LoRA واختبارات الهلوسة والسلامة.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Math Spine (11–13) + Deep Learning (Track 03)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Math Spine (11–13) + Deep Learning (Track 03)"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [تطبيع النصوص وتقطيعها (Tokenization) — **Text normalization and tokenization**](level-1-beginner/01-text-normalization-and-tokenization/README.md) | Colab Notebook | 105د | [Hugging Face LLM Course — Tokenizers Overview](https://huggingface.co/learn/llm-course/chapter2/4) · [Hugging Face Tokenizers Documentation (Rust Engine)](https://huggingface.co/docs/tokenizers/index) · [Sennrich et al. — Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) · [Kudo — Subword Regularization (Unigram LM)](https://arxiv.org/abs/1804.10959) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/01-text-normalization-and-tokenization/notebook.ipynb) | ✅ Verified Lab (T1) |
| 01b | [معالجة العربية وتقطيع اللهجات والمقاييس العربية — **Arabic NLP, dialectal tokenization & benchmarks**](level-1-beginner/01b-arabic-nlp-tokenization-and-benchmarks/README.md) | Colab Notebook | 120د | [Petrov et al. — Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) · [Koto et al. — ArabicMMLU Benchmark](https://arxiv.org/abs/2402.12840) · [Almazrouei et al. — AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/) · [Bari et al. — ALLaM: Large Language Models for Arabic and English](https://arxiv.org/abs/2407.15390) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/01b-arabic-nlp-tokenization-and-benchmarks/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [تمثيلات النصوص والتضمينات (Embeddings) — **Text representations and embeddings**](level-1-beginner/02-text-representations-and-embeddings/README.md) | Colab Notebook | 120د | [Jurafsky & Martin — Vector Semantics and Embeddings (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) · [scikit-learn — TfidfVectorizer Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) · [Hugging Face Transformers — BERT Model Documentation](https://huggingface.co/docs/transformers/model_doc/bert) · [Ethayarajh — How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) · [Kusupati et al. — Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/02-text-representations-and-embeddings/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [مهام معالجة اللغة ومقاييس تقييمها — **NLP tasks and metrics**](level-1-beginner/03-nlp-tasks-and-metrics/README.md) | Colab Notebook | 120د | [Post (WMT 2018) — A Call for Clarity in Reporting BLEU Scores (SacreBLEU)](https://aclanthology.org/W18-6319/) · [Popović (WMT 2017) — chrF++: Words Helping Character n-grams](https://aclanthology.org/W17-4770/) · [Ribeiro et al. (ACL 2020) — Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/) · [Hugging Face — Evaluate Library Documentation](https://huggingface.co/docs/evaluate/index) · [RapidFuzz Official Documentation](https://rapidfuzz.github.io/RapidFuzz/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/03-nlp-tasks-and-metrics/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [أساسيات النماذج اللغوية — **Language models basics**](level-1-beginner/04-language-models-basics/README.md) | Colab Notebook | 135د | [Hugging Face — How to Generate Text (Greedy, Beam Search, Top-k, Top-p)](https://huggingface.co/blog/how-to-generate) · [Hugging Face Transformers — Text Generation Strategies](https://huggingface.co/docs/transformers/generation_strategies) · [Holtzman et al. (ICLR 2020) — The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) · [Nguyen et al. (ICLR 2025) — Turning Up the Heat: Min-p Sampling](https://arxiv.org/abs/2407.01082) · [LLMs from Scratch — Sebastian Raschka (GitHub)](https://github.com/rasbt/LLMs-from-scratch) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/04-language-models-basics/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [مصنّف نصوص أو ملخص ذكي — **Text classifier or summarizer**](level-1-beginner/project-text-classifier-or-summarizer/README.md) (`7س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Associate: Generative AI LLMs (NCA-GENL)](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [خطوط معالجة اللغة المعتمدة على المحولات — **Transformer NLP pipelines**](level-2-intermediate/06-transformer-nlp-pipelines/README.md) | Colab Notebook | 135د | [Hugging Face LLM Course — How Transformers Work](https://huggingface.co/learn/llm-course/chapter1/3) · [Hugging Face Blog — Finally a Replacement for BERT: Introducing ModernBERT](https://huggingface.co/blog/modernbert) · [Hugging Face Transformers — ModernBERT Documentation](https://huggingface.co/docs/transformers/model_doc/modernbert) · [Warner et al. (2024) — ModernBERT Paper](https://arxiv.org/abs/2412.13663) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/06-transformer-nlp-pipelines/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07 | [استخراج الكيانات والتصنيف والتلخيص — **NER, classification and summarization**](level-2-intermediate/07-ner-classification-and-summarization/README.md) | Colab Notebook | 150د | [Hugging Face LLM Course — Token Classification (NER)](https://huggingface.co/learn/llm-course/chapter7/2) · [Hugging Face Transformers — Token Classification Guide](https://huggingface.co/docs/transformers/tasks/token_classification) · [seqeval — Strict Entity-Level Span F1 Evaluation](https://github.com/chakki-works/seqeval) · [Lample et al. (2016) — Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/07-ner-classification-and-summarization/notebook.ipynb) | ✅ Verified Lab (T1) |
| 08 | [واجهات النماذج اللغوية والمخرجات المهيكلة — **LLM APIs and structured output**](level-2-intermediate/08-llm-apis-and-structured-output/README.md) | Colab Notebook | 135د | [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Willard & Louf (2023) — Efficient Guided Generation for Large Language Models (Outlines)](https://arxiv.org/abs/2307.09702) · [Tam et al. (2024) — Let Me Speak Freely? Format Restrictions on LLMs](https://arxiv.org/abs/2408.02442) · [XGrammar — Flexible and Efficient Structured Generation Engine](https://github.com/mlc-ai/xgrammar) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/08-llm-apis-and-structured-output/notebook.ipynb) | ✅ Verified Lab (T1) |
| 09 | [أساسيات التوليد المعزز بالاسترجاع (RAG) — **RAG fundamentals**](level-2-intermediate/09-rag-fundamentals/README.md) | Colab Notebook | 135د | [Anthropic — Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) · [Ragas — RAG Evaluation Framework Docs](https://docs.ragas.io/en/stable/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/09-rag-fundamentals/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 10 | [تقييم جودة النصوص المولّدة — **Generation evaluation**](level-2-intermediate/10-generation-evaluation/README.md) | Colab Notebook | 120د | [Ragas — Evaluation Framework for RAG & GenAI](https://docs.ragas.io/en/stable/) · [Promptfoo — Open-Source LLM Evaluation Docs](https://www.promptfoo.dev/docs/intro/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/10-generation-evaluation/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [مساعد RAG موثّق بالمصادر — **Grounded RAG assistant**](level-2-intermediate/project-grounded-rag-assistant/README.md) (`8س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Google Cloud Generative AI Leader](https://cloud.google.com/learn/certification/generative-ai-leader) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [الضبط الدقيق وتقنيات PEFT و LoRA — **Fine-tuning, PEFT and LoRA**](level-3-advanced/11-fine-tuning-peft-and-lora/README.md) | Colab Notebook | 210د | [Hu et al. — LoRA: Low-Rank Adaptation of LLMs](https://arxiv.org/abs/2106.09685) · [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/11-fine-tuning-peft-and-lora/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 12 | [تقنيات RAG المتقدمة وإعادة الترتيب — **Advanced RAG and reranking**](level-3-advanced/12-advanced-rag-and-reranking/README.md) | Colab Notebook | 135د | [Microsoft Azure AI Search — Hybrid Search & RRF](https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking) · [Qdrant — Vector Search Documentation](https://qdrant.tech/documentation/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/12-advanced-rag-and-reranking/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 13 | [اختبارات الهلوسة والالتزام بالمصدر — **Hallucination and groundedness tests**](level-3-advanced/13-hallucination-and-groundedness-tests/README.md) | Colab Notebook | 120د | [Anthropic — Reduce Hallucinations & Grounding Guardrails](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations) · [Ragas — RAG Evaluation Framework Docs](https://docs.ragas.io/en/stable/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/13-hallucination-and-groundedness-tests/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 14 | [مدخل إلى التوليد متعدد الوسائط — **Multimodal generation overview**](level-3-advanced/14-multimodal-generation-overview/README.md) | Colab Notebook | 120د | [OpenAI — Vision & Multimodal Prompting Guide](https://developers.openai.com/api/docs/guides/images-vision) · [Hugging Face LLM Course — Chapter 1](https://huggingface.co/learn/llm-course/chapter1/1) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/14-multimodal-generation-overview/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 15 | [تقييم السلامة والتحيز — **Safety and bias assessment**](level-3-advanced/15-safety-and-bias-assessment/README.md) | Colab Notebook | 120د | [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) · [OWASP Top 10 for LLM Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/15-safety-and-bias-assessment/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [نموذج لغوي مضبوط بدقة مع تقييم شامل — **Fine-tuned LLM with evaluation**](level-3-advanced/project-fine-tuned-llm-with-evaluation/README.md) (`12.5س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Databricks Certified Generative AI Engineer Associate](https://www.databricks.com/learn/certification/genai-engineer-associate) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [معمارية أنظمة النماذج اللغوية الكبيرة — **LLM system architecture**](level-4-professional/16-llm-system-architecture/README.md) | Colab Notebook | 165د | [Anthropic — Building Effective Agents & LLM Workflows](https://www.anthropic.com/research/building-effective-agents) · [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/16-llm-system-architecture/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 17 | [كفاءة الاستدلال والتكميم (Quantization) — **Inference efficiency and quantization**](level-4-professional/17-inference-efficiency-and-quantization/README.md) | Colab Notebook | 165د | [Hugging Face — Quantization Overview (INT8 / NF4 / AWQ)](https://huggingface.co/docs/transformers/quantization/overview) · [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/17-inference-efficiency-and-quantization/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 18 | [القياس المعياري واختبار الاختراق (Red Teaming) — **Benchmarking and red teaming**](level-4-professional/18-benchmarking-and-red-teaming/README.md) | Colab Notebook | 150د | [OWASP — Top 10 for Large Language Model Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) · [Promptfoo — Open-Source LLM Red-Teaming & Evals](https://www.promptfoo.dev/docs/intro/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/18-benchmarking-and-red-teaming/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [حوكمة البيانات والخصوصية — **Data governance and privacy**](level-4-professional/19-data-governance-and-privacy/README.md) | Case Study Worksheet | 90د | [OWASP — Sensitive Information Disclosure in LLMs](https://owasp.org/projects/top-10-for-large-language-model-applications) · [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) | Worksheet | 🔧 قيد الترقية (T2) |
| 20 | [تطبيق ذكاء توليدي في بيئة الإنتاج — **Production GenAI application**](level-4-professional/20-production-genai-application/README.md) | Colab Notebook | 210د | [OpenAI — Production Best Practices for LLM Apps](https://developers.openai.com/api/docs/guides/production-best-practices) · [LLMs from Scratch — Sebastian Raschka (GitHub)](https://github.com/rasbt/LLMs-from-scratch) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/20-production-genai-application/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [خدمة ذكاء توليدي إنتاجية مع اختبارات سلامة — **Production GenAI service with safety tests**](level-4-professional/project-production-genai-service-safety-tests/README.md) (`16س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Professional: Generative AI LLMs (NCP-GENL)](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-professional/) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 05 — الوكلاء الأذكياء (Agentic AI)**](../05-agentic-ai/README.md) — تصميم وبناء الوكلاء الأذكياء من استدعاء الأدوات وواجهات MCP والموافقة البشرية إلى تنسيق الوكلاء المتعددين والحوكمة الإنتاجية.
- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
