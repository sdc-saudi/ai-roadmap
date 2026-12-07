[⬅️ المحطة السابقة](../05-fastapi-and-async-services/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-vector-stores-and-indexing/README.md)

---

# المحطة 06 — `Embeddings and semantic search` | التمثيلات الدلالية والبحث الدلالي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/06-embeddings-and-semantic-search/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 05 — خدمات FastAPI والبرمجة غير المتزامنة](../05-fastapi-and-async-services/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/semantic_search_engine.py`](examples/semantic_search_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

البحث التقليدي بالكلمات المفتاحية يفشل عندما يبحث المستخدم عن «*تجميد الحساب*» بينما المستند يحتوي على «*إيقاف الاشتراك مؤقتاً*»!  
تحوّل **التمثيلات الدلالية (`Embeddings`)** النصوص إلى متجهات رقمية تعكس **المعنى والسياق** بحيث تتقارب العبارات ذات المعنى المتشابه في الفضاء الشعاعي، وتُقاس درجة القرب عبر **التشابه الجيبي (`Cosine Similarity`)**—وهو حجر الأساس لكل أنظمة الاسترجاع (`RAG`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم مفهوم تمثيل النصوص في فضاء متجهي (`Dense Vector Space`) وكيفية حساب `Dot Product` و`Cosine Similarity`.
2. تطبيق تطبيع النصوص العربية (توحيد الألف `أ/إ/آ` والتاء المربوطة وإزالة التشكيل) قبل التمثيل أو الفهرسة.
3. بناء محرك بحث دلالي/تقاربي مصغّر يرتب المستندات حسب أعلى تشابه دلالي (`Top-K`).
4. التمييز بين **استعلام الكلمات (`Lexical Search`)** و**البحث الدلالي (`Dense Embeddings`)** ومتى يتفوق كل منهما.

---

## 3. الشرح المفاهيمي والتقني المركز

### خطوات البحث الدلالي وتشابه جيب التمام (`Cosine Similarity`)

```mermaid
flowchart LR
    Q["سؤال المستخدم"] --> NORM["تطبيع النص (عربي/إنجليزي)"]
    NORM --> EMB["تحويل إلى متجه (Embedding Vector)"]
    EMB --> SIM["حساب Cosine Similarity ضد كل مستند"]
    SIM --> TOPK["إرجاع أعلى K نتائج"]
```

$$\text{CosineSimilarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$$

- تتراوح القيمة بين `-1` و`+1` (وعادة بين `0` و`1` في تمثيلات النصوص الموجبة).
- عند تطبيع المتجهات مسبقاً ليصبح طول كل متجه `1` (`Unit Norm`)، يصبح معامل `Cosine Similarity` مساوياً تماماً لحاصل الضرب النقطي (`Dot Product`)!

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره على نتائج البحث | الحل الصحيح |
| :--- | :--- | :--- |
| استخدام نموذج Embeddings مخصص للإنجليزية فقط مع بيانات عربية | تنخفض جودة الاسترجاع بشدة في الاستعلامات العربية | اختيار نموذج متعدد اللغات أو داعم للعربية (مثل `bge-m3` أو `text-embedding-3`) مع تطبيع النص |
| خلط متجهات من نموذجين مختلفين في نفس الفهرس | تصبح حسابات المسافة بلا معنى تماماً! | حفظ معرّف النموذج (`model_id`) وإعادة الفهرسة عند تغيير النموذج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — فصل Building Search Applications & Embeddings.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — مفاهيم تقييم الاسترجاع وربط البحث بالاستجابات.

### ب) مصادر إضافية مختارة
- [OpenAI — Vector Embeddings Guide](https://platform.openai.com/docs/guides/embeddings) — مرجع عملي لاختيار النماذج والأبعاد وتقليل الأبعاد.
- [MTEB Leaderboard (Hugging Face)](https://huggingface.co/spaces/mteb/leaderboard) — لوحة المقارنة المعيارية العالمية لنماذج التضمين (تشمل معايير العربية).


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN)* — *الرياضيات البسيطة لمقياس التشابه الجيبي في البحث الدلالي.*
- [freeCodeCamp.org — Vector Search RAG Tutorial](https://www.youtube.com/watch?v=JEBDfGqrAUA) *(EN)* — *تحويل النصوص إلى متجهات والبحث حسب المعنى.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني المثال محرك بحث ثنائي اللغة بدون اعتماديات خارجية يجمع بين **تطبيع العربية** وتمثيل الكلمات عبر المقاطع الحرفية (**Character N-grams / TF-IDF**) وحساب `Cosine Similarity` لترتيب وثائق SDC وإرجاع أعلى `Top-K` نتائج.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/semantic_search_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تطبيق عتبة التشابه `min_score` وإضافة وثيقة `RAG citations` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين تطبيع المتجهات وحساب `Cosine Similarity`.
- [ ] إدراك أهمية تطبيع الحروف العربية واختيار نماذج تضمين تدعم العربية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/semantic_search_engine.py`](examples/semantic_search_engine.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../05-fastapi-and-async-services/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-vector-stores-and-indexing/README.md)
