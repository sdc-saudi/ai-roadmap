[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتوسط](../level-2-intermediate/README.md) · [المستوى التالي](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** اللغة والذكاء التوليدي (`NLP & Generative AI`) · **المحطات:** `11`، `11b`، `12b`، `13`–`15` · **المشروع الختامي:** [`project-fine-tuned-llm-with-evaluation`](project-fine-tuned-llm-with-evaluation/README.md)

يركّز هذا المستوى على البنية المتقدمة لتخصيص ومواءمة وتقييم النماذج اللغوية الكبيرة: تنقية البيانات وتدريب محوّلات **`PEFT / LoRA / QLoRA`** والتعبئة المعزولة **`4D Block-Diagonal`**، ومواءمة ما بعد التدريب عبر **`SFT / DPO / SimPO / ORPO`** وكشف اختراق المكافأة، وبنية **السياق الطويل وتمديد `RoPE / YaRN` والتفاعل المتأخر `ColBERT MaxSim` وموازنة كاش `KV` مقابل `RAG`**، ثم اختبارات الهلوسة والالتزام بالمصدر، والتوليد متعدد الوسائط، وتقييم السلامة والتحيّز.

> **ملاحظة مسار متقاطع (دمج البحث الهجين `Advanced RAG`):** دُمج تنفيذ البحث الهجين وإعادة الترتيب (`BM25 + Qdrant + RRF + Cross-Encoder Reranking`) في مرجعه التطبيقي الموحّد داخل [المسار `01` — المحطة `10`: الاسترجاع المتقدم وإعادة الترتيب](../../01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/README.md)، مع ربطه بهندسة السياق في [المسار `01` — المحطة `11b`](../../01-ai-engineering/level-3-advanced/11b-context-engineering-and-long-context-patterns/README.md)؛ بينما تتخصص المحطة `12b` هنا في البنية الداخلية لنماذج اللغة (`RoPE/YaRN` و`ColBERT MaxSim` وحسابات `KV Prefix-Cache`).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **11** | [الضبط الدقيق وتقنيات `PEFT` و`LoRA / QLoRA` والتعبئة المعزولة — **Fine-tuning, PEFT and LoRA**](11-fine-tuning-peft-and-lora/README.md) | Colab Notebook | [`lora_peft_simulator.py`](11-fine-tuning-peft-and-lora/examples/lora_peft_simulator.py) |
| **11b** | [ما بعد التدريب ومواءمة التفضيلات (`SFT / DPO / SimPO / ORPO`) — **Post-training alignment**](11b-post-training-sft-dpo-and-alignment/README.md) | Colab Notebook | [`post_training_dpo_lab.py`](11b-post-training-sft-dpo-and-alignment/examples/post_training_dpo_lab.py) |
| **12b** | [السياق الطويل وتمديد `RoPE / YaRN` و`ColBERT` وموازنة كاش `KV` مقابل `RAG` — **Long-context internals vs RAG**](12b-long-context-caching-vs-rag/README.md) | Colab Notebook | [`long_context_rope_colbert_lab.py`](12b-long-context-caching-vs-rag/examples/long_context_rope_colbert_lab.py) |
| **13** | [اختبارات الهلوسة عبر `NLI Cross-Encoder` والانتروبيا الدلالية ومعايرة الامتناع — **Hallucination and groundedness tests**](13-hallucination-and-groundedness-tests/README.md) | Colab Notebook | [`hallucination_groundedness_suite.py`](13-hallucination-and-groundedness-tests/examples/hallucination_groundedness_suite.py) |
| **14** | [التوليد متعدد الوسائط ورقَع الرؤية `ViT` وطيف `Log-Mel` ومستخرج الفواتير العربي — **Multimodal generation overview**](14-multimodal-generation-overview/README.md) | Colab Notebook | [`multimodal_payload_fusion.py`](14-multimodal-generation-overview/examples/multimodal_payload_fusion.py) |
| **15** | [مصنّفات السلامة المخصّصة وكشف التحيّز والرفض المفرط عبر اللهجات العربية — **Safety and bias assessment**](15-safety-and-bias-assessment/README.md) | Colab Notebook | [`safety_and_bias_evaluator.py`](15-safety-and-bias-assessment/examples/safety_and_bias_evaluator.py) |
| **المشروع** | [**مشروع المستوى: خط ضبط دقيق بمحوّلات `LoRA` وبوابة تقييم وإطلاق حقيقية — Fine-tuned LLM with evaluation**](project-fine-tuned-llm-with-evaluation/README.md) | Capstone Project | [`starter/lora_eval_pipeline.py`](project-fine-tuned-llm-with-evaluation/starter/lora_eval_pipeline.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 11](11-fine-tuning-peft-and-lora/README.md)
