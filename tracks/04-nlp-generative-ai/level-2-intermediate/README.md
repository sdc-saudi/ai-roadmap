[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى التالي](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** اللغة والذكاء التوليدي (`NLP & Generative AI`) · **المحطات:** `06`–`08` و`10` · **المشروع الختامي:** [`project-grounded-rag-assistant`](project-grounded-rag-assistant/README.md)

ينتقل هذا المستوى من التأسيس اللغوي إلى بناء وتقييم أنظمة **المحولات والنماذج اللغوية الكبيرة (`LLMs`)** في الواقع الهندسي: تشغيل رؤوس المُشفّرات ثنائية الاتجاه (`BERT` و`ModernBERT` و`QA Span` والتجميع الديناميكي المرتّب بالطول)، وتنفيذ استخراج الكيانات بمحاذاة `-100` و`Linear-Chain CRF` ومقياس `Strict Entity Span F1`، وبناء فكّ التشفير المقيّد بالقواعد (`transformers.LogitsProcessor` و`FSM` و`Pydantic v2`)، ثم تقييم جودة التوليد العربي وثنائي اللغة عبر `chrF++` ومعايرة تحيّزات `LLM-as-a-Judge` وترتيب `Bradley-Terry / Elo`.

> **ملاحظة مسار متقاطع (دمج أساسيات `RAG`):** دُمجت أساسيات **التوليد المعزز بالاسترجاع (`RAG`)** والاستشهاد بالمصادر في مرجعها التطبيقي الموحد داخل [المسار `01` — المحطة `08`: خطوط `RAG` والاستشهادات](../../01-ai-engineering/level-2-intermediate/08-rag-pipelines-and-citations/README.md) منعاً للتكرار، بينما يركّز هذا المستوى على عمق نماذج `NLP` وفكّ التشفير المقيّد والتقييم الإحصائي للتوليد قبل الانتقال إلى `PEFT / QLoRA` ومواءمة `DPO` ومعمارية السياق الطويل في المستوى المتقدم.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [خطوط معالجة اللغة بالمُشفّرات ثنائية الاتجاه — **Transformer NLP pipelines**](06-transformer-nlp-pipelines/README.md) | Colab Notebook | [`transformer_pipeline_sim.py`](06-transformer-nlp-pipelines/examples/transformer_pipeline_sim.py) |
| **07** | [استخراج الكيانات بمحاذاة `-100` و`Linear-Chain CRF` — **NER, classification and summarization**](07-ner-classification-and-summarization/README.md) | Colab Notebook | [`ner_classify_summarize.py`](07-ner-classification-and-summarization/examples/ner_classify_summarize.py) |
| **08** | [فكّ التشفير المقيّد بالقواعد والمخرجات المهيكلة — **LLM APIs and structured output**](08-llm-apis-and-structured-output/README.md) | Colab Notebook | [`structured_llm_adapter.py`](08-llm-apis-and-structured-output/examples/structured_llm_adapter.py) |
| **10** | [تقييم جودة النصوص المولّدة ومعايرة الحكّام و`Bradley-Terry` — **Generation evaluation**](10-generation-evaluation/README.md) | Colab Notebook | [`generation_eval_harness.py`](10-generation-evaluation/examples/generation_eval_harness.py) |
| **المشروع** | [**مشروع المستوى: منظومة استخراج الكيانات والتوليد المقيّد والتقييم الموثّق — Grounded RAG assistant**](project-grounded-rag-assistant/README.md) | Capstone Project | [`starter/nlp_seq_gen_pkg/artifacts_and_cli.py`](project-grounded-rag-assistant/starter/nlp_seq_gen_pkg/artifacts_and_cli.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-transformer-nlp-pipelines/README.md)
