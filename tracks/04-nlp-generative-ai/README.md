<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 04 — اللغة والذكاء التوليدي | NLP & Generative AI

> معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة من التقطيع والتمثيلات النصية إلى RAG والضبط الدقيق بـ LoRA واختبارات الهلوسة والسلامة.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + ML basics` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **مرحلة البناء المخططة** | `Phase 4` · 🚧 قيد الإعداد |
| **المرجع الرسمي** | [تحميل ملف الـ PDF الرسمي](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات الأربعة

```mermaid
flowchart LR
    PRE["قبل البدء: Python + ML basics"] --> L1["المستوى 1: المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المصادر المرجعية (PDF) | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 01 | تطبيع النصوص وتقطيعها (Tokenization) — **Text normalization and tokenization** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 02 | تمثيلات النصوص والتضمينات (Embeddings) — **Text representations and embeddings** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 03 | مهام معالجة اللغة ومقاييس تقييمها — **NLP tasks and metrics** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 04 | أساسيات النماذج اللغوية — **Language models basics** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 05 | هندسة الأوامر واستخدام النماذج — **Prompting and model usage** | Colab Notebook | [ChatGPT Prompt Engineering for Developers](https://www.deeplearning.ai/courses/chatgpt-prompt-eng) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |

> 🏁 **مشروع المستوى المبتدئ:** مصنّف نصوص أو ملخص ذكي — **Text classifier or summarizer** (🚧 قيد الإعداد)  
> 🎓 **الشهادة المقترحة:** `NVIDIA NCA-GENL` (🔍 قيد التحقق)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المصادر المرجعية (PDF) | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 06 | خطوط معالجة اللغة المعتمدة على المحولات — **Transformer NLP pipelines** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 07 | استخراج الكيانات والتصنيف والتلخيص — **NER, classification and summarization** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 08 | واجهات النماذج اللغوية والمخرجات المهيكلة — **LLM APIs and structured output** | Colab Notebook | [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) | — | 🚧 قيد الإعداد |
| 09 | أساسيات التوليد المعزز بالاسترجاع (RAG) — **RAG fundamentals** | Colab Notebook | [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 10 | تقييم جودة النصوص المولّدة — **Generation evaluation** | Colab Notebook | [Evaluating and Debugging Generative AI](https://www.deeplearning.ai/courses/evaluating-debugging-generative-ai) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |

> 🏁 **مشروع المستوى المتوسط:** مساعد RAG موثّق بالمصادر — **Grounded RAG assistant** (🚧 قيد الإعداد)  
> 🎓 **الشهادة المقترحة:** `Google Cloud Generative AI Leader` (🔍 قيد التحقق)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المصادر المرجعية (PDF) | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 11 | الضبط الدقيق وتقنيات PEFT و LoRA — **Fine-tuning, PEFT and LoRA** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 12 | تقنيات RAG المتقدمة وإعادة الترتيب — **Advanced RAG and reranking** | Colab Notebook | [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 13 | اختبارات الهلوسة والالتزام بالمصدر — **Hallucination and groundedness tests** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 14 | مدخل إلى التوليد متعدد الوسائط — **Multimodal generation overview** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 15 | تقييم السلامة والتحيز — **Safety and bias assessment** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |

> 🏁 **مشروع المستوى المتقدم:** نموذج لغوي مضبوط بدقة مع تقييم شامل — **Fine-tuned LLM with evaluation** (🚧 قيد الإعداد)  
> 🎓 **الشهادة المقترحة:** `Databricks Generative AI certification` (🔍 قيد التحقق)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المصادر المرجعية (PDF) | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :---: |
| 16 | معمارية أنظمة النماذج اللغوية الكبيرة — **LLM system architecture** | Colab Notebook | [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) · [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) | — | 🚧 قيد الإعداد |
| 17 | كفاءة الاستدلال والتكميم (Quantization) — **Inference efficiency and quantization** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 18 | القياس المعياري واختبار الاختراق (Red Teaming) — **Benchmarking and red teaming** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 19 | حوكمة البيانات والخصوصية — **Data governance and privacy** | Case Study Worksheet | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |
| 20 | تطبيق ذكاء توليدي في بيئة الإنتاج — **Production GenAI application** | Colab Notebook | [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) · [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) | — | 🚧 قيد الإعداد |

> 🏁 **مشروع المستوى المحترف:** خدمة ذكاء توليدي إنتاجية مع اختبارات سلامة — **Production GenAI service with safety tests** (🚧 قيد الإعداد)  
> 🎓 **الشهادة المقترحة:** `NVIDIA NCP-GENL` (🔍 قيد التحقق)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 01 — هندسة الذكاء الاصطناعي (AI Engineering)**](../01-ai-engineering/README.md) — بناء أنظمة وتطبيقات ذكاء اصطناعي متكاملة من واجهات النماذج وخطوط الاسترجاع (RAG) إلى التقييم والمراقبة والتوسع الإنتاجي.
- [**المسار 03 — التعلّم العميق (Deep Learning)**](../03-deep-learning/README.md) — فهم وتطبيق الشبكات العصبية العميقة بـ PyTorch من الموترات والتفاضل التلقائي إلى المحولات (Transformers) والتدريب الموزع والاستدلال الفعّال.
