[⬅️ المحطة السابقة](../01-text-normalization-and-tokenization/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-nlp-tasks-and-metrics/README.md)

---

# المحطة 02 — `Text representations and embeddings` | تمثيلات النصوص والتضمينات (Embeddings)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/02-text-representations-and-embeddings/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — تطبيع النصوص وتقطيعها](../01-text-normalization-and-tokenization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tfidf_and_embeddings_search.py`](examples/tfidf_and_embeddings_search.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الحواسيب لا تقرأ الكلمات مباشرة، بل تتعامل مع متجهات رقمية. يتراوح التمثيل النصي من الطرق الإحصائية المتناثرة مثل **`Bag-of-Words` و`TF-IDF`** إلى التمثيلات الكثيفة منخفضة الأبعاد (**`Dense Embeddings`**) التي تضع النصوص المتقاربة في المعنى أو الصرف في مناطق متجاورة داخل الفضاء الشعاعي.
فهم كيفية حساب التشابه بجيب التمام (`Cosine Similarity`) ومتى يكفي `TF-IDF` مقابل التضمينات الكثيفة هو حجر الأساس لكل محركات البحث الدلالي وأنظمة `RAG`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مصفوفة **`TF-IDF`** بتطبيع `L2` وحساب أوزان الكلمات النادرة مقابل الشائعة.
2. توليد تضمينات كثيفة ثابتة الأبعاد (`Dense Embeddings`) عبر الإسقاط العشوائي على المقاطع الحرفية (`Char N-grams`) لالتقاط الجذور العربية.
3. تطبيق مقياس **تشابه جيب التمام (`Cosine Similarity`)** لترتيب الوثائق حسب صلتها بالاستعلام.
4. مقارنة البحث اللفظي (`TF-IDF`) بالبحث الدلالي/المورفولوجي عند تغيّر صيغة الكلمات.

---

## 3. الشرح المفاهيمي والتقني المركز

### من التمثيل اللفظي المتناثر إلى التمثيل الكثيف

```mermaid
flowchart LR
    TXT["Arabic/English Text"] --> LEX["Word Tokens -> Sparse TF-IDF Vector"]
    TXT --> CHR["Char 3-grams + Words -> Dense 64-d Embedding"]
    LEX --> COS["Cosine Similarity (dot product after L2 norm)"]
    CHR --> COS
    COS --> RANK["Top-K Semantic Ranking"]
```

### مقارنة سريعة بين TF-IDF و Dense Embeddings

| الخاصية | `TF-IDF` (تمثيل متناثر) | `Dense Embeddings` (تمثيل كثيف) |
| :--- | :--- | :--- |
| **حجم المتجه** | بطول القاموس (آلاف الأبعاد، معظمها أصفار) | بعد ثابت صغير (`64` إلى `3072`) |
| **نقاط القوة** | مطابقة الكلمات الدقيقة والرموز والمصطلحات (`API`، `PDPL`) | التقاط المعاني المتقاربة والاختلافات الصرفية |
| **نقطة الضعف** | يفشل عند استخدام مرادف أو تصريف مختلف | قد يُضعف مطابقة رقم مرجعي دقيق وحده |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| مقارنة المتجهات بالضرب القياسي دون تطبيع `L2` | تتفوق المستندات الطويلة تلقائياً على المستندات الدقيقة القصيرة | تطبيق `l2_normalize()` قبل حساب `cosine_similarity` |
| نسيان توحيد التطبيع بين مرحلة الفهرسة ومرحلة الاستعلام | تتشتت التمثيلات العربية بسبب التشكيل و`أ/ا` | استدعاء نفس دالة `normalize_tokens()` للطرفين |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التأسيس الشامل لمعالجة اللغات الطبيعية من المتجهات والاحتمالات إلى المحولات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — سلسلة عملية لبناء تطبيقات الذكاء التوليدي وهندسة الأوامر ونشر النماذج.

### ب) مصادر إضافية مختارة
- [Jurafsky & Martin — Vector Semantics and Embeddings (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — الفصل الكامل حول فضاء المتجهات وTF-IDF وWord2Vec وتشابه جيب التمام.
- [Hugging Face — Getting Started with Embeddings](https://huggingface.co/blog/getting-started-with-embeddings) — دليل عملي لاستخدام التضمينات النصية وبناء البحث الدلالي.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN)* — *فهم متجهات الكلمات والتشابه الدلالي في الفضاء المتجهي.*
- [freeCodeCamp.org — Vector Search RAG Tutorial](https://www.youtube.com/watch?v=JEBDfGqrAUA) *(EN)* — *توليد التضمينات النصية والبحث عن المقاطع المتقاربة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن المثال محرك بحث يعتمد على `TF-IDF` مقابل محرك بحث بتمثيل كثيف (`DenseProjectionEmbedder`) على مجموعة مستندات عربية وإنجليزية مع استعلامات متقاربة صرفياً.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/tfidf_and_embeddings_search.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — دمج الدرجات الهجينة ومعايرة أوزان التضمين (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من أن طول المتجه المطبّع بمعيار `L2` يساوي `1.0`.
- [ ] فهم سبب تفوق `Char N-grams` على `TF-IDF` في الكلمات العربية المتصرفة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/tfidf_and_embeddings_search.py`](examples/tfidf_and_embeddings_search.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-text-normalization-and-tokenization/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-nlp-tasks-and-metrics/README.md)
