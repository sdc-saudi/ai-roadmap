[⬅️ المحطة السابقة](../../level-1-beginner/05-prompting-and-model-usage/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-ner-classification-and-summarization/README.md)

---

# المحطة 06 — `Transformer NLP pipelines` | خطوط معالجة اللغة المعتمدة على المحولات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/06-transformer-nlp-pipelines/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المبتدئ — المحطات `01`–`05`](../../level-1-beginner/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/transformer_pipeline_sim.py`](examples/transformer_pipeline_sim.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أحدثت معمارية **المحولات (`Transformers`)** ثورة في معالجة اللغة باستبدال التكرار التسلسلي البطيء (`RNNs`) بآلية **الانتباه الذاتي المتوازي (`Self-Attention`)**.
عند استخدام خط معالجة جاهز (`Transformer Pipeline`) سواء للتصنيف (`Encoder-only` مثل `BERT / AraBERT`) أو للتوليد (`Decoder-only` مثل `GPT / Llama`) أو للترجمة (`Encoder-Decoder`)، يمر كل نص بمراحل ثابتة: التقطيع، إضافة الإشارات الموضعية، حساب مصفوفة الانتباه مع القناع المناسب (`Bidirectional` مقابل `Causal`)، ثم التجميع والإخراج.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ معادلة **الانتباه الذاتي المقيّس (`Scaled Dot-Product Attention`)** رياضياً وبرمجياً من الصفر.
2. التمييز عملياً بين قناع الانتباه ثنائي الاتجاه (**`Encoder`**) والقناع السببي الأحادي الاتجاه (**`Decoder`**).
3. تضمين **الترميز الموضعي (`Positional Encoding`)** لتمييز ترتيب الكلمات داخل التسلسل المتوازي.
4. قياس أثر **معالجة الدفعات (`Batching`)** على عدد الاستدعاءات والزمن الكلي في خطوط المحولات.

---

## 3. الشرح المفاهيمي والتقني المركز

### مراحل خط المعالجة في المحولات (Transformer Pipeline)

```mermaid
flowchart LR
    IN["Input Text"] --> TOK["Tokenizer + Positional Signal"]
    TOK --> ATTN["Scaled Dot-Product Attention<br/>softmax(Q K^T / sqrt(d_k)) V"]
    ATTN --> MASK{"Architecture Type?"}
    MASK -- "Encoder (BERT/AraBERT)" --> BI["Bidirectional Context -> Mean Pool -> Classify/NER"]
    MASK -- "Decoder (GPT/Llama)" --> CAU["Causal Mask (j <= i) -> Next-Token Prediction"]
```

### متى نختار Encoder مقابل Decoder مقابل Encoder-Decoder؟

| العائلة المعمارية | اتجاه الانتباه | أمثلة شهيرة | المهام الأنسب |
| :--- | :--- | :--- | :--- |
| **`Encoder-Only`** | ثنائي الاتجاه (يرى كامل الجملة) | `AraBERT`، `RoBERTa` | التصنيف، استخراج الكيانات (`NER`)، التضمينات |
| **`Decoder-Only`** | سببي (`Causal`: يرى السابق فقط) | `GPT`، `Llama`، `Qwen` | التوليد الحر، المحادثة، التعليمات العامة |
| **`Encoder-Decoder`** | ثنائي للمدخل + سببي للمخرج | `T5`، `mBART` | الترجمة الآلية والتلخيص المقيّد بنص |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير جمل الدفعة بدون قناع حشو (`Padding Mask`) | ينتبه النموذج لرموز `<PAD>` الفارغة ويشوّه التمثيل | ضبط أوزان الانتباه للرموز المحشوة إلى `-∞` قبل `softmax` |
| استدعاء النموذج جملةً تلو الأخرى في الإنتاج (`batch_size=1`) | إهدار موارد المعالج وبطء معالجة المستندات | تجميع الطلبات في دفعات متوازنة (`Micro-batching`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — الانتقال من النماذج التقليدية إلى معماريات المحولات (`Transformers`) والتوليد الموثق.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم واجهات النماذج اللغوية وتطبيقات `RAG` وتقييم المخرجات.

### ب) مصادر إضافية مختارة
- [Hugging Face NLP Course — How Transformers Work](https://huggingface.co/learn/nlp-course/chapter1/3) — شرح عملي لمعمارية Encoder وDecoder وخطوط المعالجة.
- [Jay Alammar — The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — الشرح البصري المرجعي لعملية Self-Attention وQ/K/V.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Transformers, the Tech Behind LLMs (Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(EN)* — *تشريح معمارية Transformer في معالجة اللغة.*
- [Prof. Ryan Ahmed — Hugging Face Tutorial for Beginners](https://www.youtube.com/watch?v=3xLTD5wSBEs) *(EN)* — *بناء خطوط معالجة لغة متكاملة عبر Hugging Face Pipelines.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي المثال آلية `Scaled Dot-Product Attention` مع التبديل بين وضع `Encoder` ثنائي الاتجاه ووضع `Decoder` بالقناع السببي، ومقارنة زمن الدفعات (`batch_size=1` مقابل `4`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/transformer_pipeline_sim.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة قناع الحشو (Padding Mask) والانتباه متعدد الرؤوس (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التأكد من أن القناع السببي يجعل احتمال الانتباه للرموز المستقبلية مساوياً `0.0`.
- [ ] فهم الفرق بين عائلات `Encoder` و`Decoder` في اختيار خط المعالجة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/transformer_pipeline_sim.py`](examples/transformer_pipeline_sim.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-prompting-and-model-usage/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-ner-classification-and-summarization/README.md)
