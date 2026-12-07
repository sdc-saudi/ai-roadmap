[⬅️ المحطة السابقة](../11-fine-tuning-peft-and-lora/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-hallucination-and-groundedness-tests/README.md)

---

# المحطة 12 — `Advanced RAG and reranking` | تقنيات RAG المتقدمة وإعادة الترتيب

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/12-advanced-rag-and-reranking/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — الضبط الدقيق وتقنيات PEFT و LoRA](../11-fine-tuning-peft-and-lora/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في قواعد المعرفة الحقيقية، يفشل البحث بالمتجهات الدلالية وحده أحياناً أمام الأكواد الدقيقة مثل `ERR-401` أو أسماء المنتجات، بينما يفشل البحث اللفظي (`BM25`) عند اختلاف المرادفات.
يرفع **الاسترجاع المتقدم (`Advanced RAG`)** الدقة إلى مستويات إنتاجية عبر مرحلتين: **الاسترجاع الهجين (`Hybrid Search`)** المدمج بخوارزمية **`RRF` (`Reciprocal Rank Fusion`)** لجلب أفضل المرشحين، ثم **إعادة الترتيب المشتركة (`Cross-Encoder Reranking`)** لرفع أدق `3` مقاطع إلى القمة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء محرك بحث لفظي بمعادلة **`BM25`** القياسية (`k1=1.5`، `b=0.75`).
2. دمج قوائم ترتيب غير متجانسة المقياس عبر **`Reciprocal Rank Fusion (RRF)`** (`1 / (k + rank)`).
3. تنفيذ طبقة **إعادة الترتيب (`Reranking`)** تقيّم تطابق الثنائيات اللفظية والسياق المشترك بين الاستعلام والمقطع.
4. قياس تحسن ترتيب المركز الأول (`MRR`) مقارنة بالبحث الأحادي.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط الاسترجاع الهجين وإعادة الترتيب (Retrieve -> Fuse -> Rerank)

```mermaid
flowchart LR
    Q["User Query"] --> BM["BM25 Lexical Search<br/>(Exact Codes & Terms)"]
    Q --> DEN["Dense Vector Search<br/>(Semantics & Morphology)"]
    BM --> RRF["Reciprocal Rank Fusion<br/>score = sum 1/(60 + rank)"]
    DEN --> RRF
    RRF --> CAN["Top-N Candidates"]
    CAN --> RR["Cross-Encoder Reranker<br/>(Joint Query-Doc Scoring)"]
    RR --> TOP["Top-K Context to LLM"]
```

### لماذا نجمع RRF مع Reranking؟
- **`RRF` بلا معايير حساسة:** لا يحتاج لمعايرة درجات `BM25` غير المحدودة مع درجات `Cosine` المحصورة في `[0, 1]`؛ لأنه يعتمد على **الترتيب (`Rank`)** فقط.
- **`Reranker` في المرحلة الثانية فقط:** تقييم الاستعلام مع كل وثيقة معاً مكلف حسابياً؛ لذا نطبقه على أعلى `N` مرشحين فقط لا على قاعدة المعرفة بأكملها.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| جمع درجة `BM25` الخام مع `Cosine` مباشرة (`0.5*bm25 + 0.5*cos`) | تهيمن `BM25` لأن قيمها قد تصل إلى `15.0` مقابل `0.8` لتشابه جيب التمام (`Cosine`) | استخدام `RRF` القائم على الرتب أو تطبيع `Min-Max` قبل الجمع |
| تمرير `15` مقطعاً كاملاً إلى النموذج اللغوي (`LLM`) دون إعادة ترتيب (`Rerank`) | ارتفاع التكلفة وتشتت النموذج بمقاطع متوسطة الجودة (`Lost in the Middle`) | تقليص السياق إلى أعلى `3` مقاطع بعد إعادة الترتيب |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) — الاسترجاع الهجين، توسعة الاستعلام، وإعادة الترتيب في أنظمة RAG.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — المبادئ المتقدمة لتمثيل اللغة والاسترجاع وتقليص الهلوسة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيقات الذكاء التوليدي المتقدمة: الضبط الدقيق، الوسائط المتعددة، والسلامة.

### ب) مصادر إضافية مختارة
- [Microsoft Azure AI Search — Hybrid Search & RRF](https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking) — شرح تطبيقي لكيفية عمل RRF في محركات البحث المؤسسية.
- [Cohere — Reranking in Production RAG](https://cohere.com/rerank) — دليل استخدام نماذج Cross-Encoder Rerankers لتحسين دقة الاسترجاع.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تقنيات RAG المتقدمة والبحث الهجين وإعادة الترتيب.*
- [Elastic — How Model Context Protocol Works with RAG](https://www.youtube.com/watch?v=twlL3szE38s) *(EN)* — *تطوير محركات الاسترجاع السياقي للبيانات المعقدة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك `HybridRRFEngine` يجمع `BM25` مع البحث الكثيف عبر `RRF` ثم يعيد ترتيب المرشحين عبر `cross_rerank`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/hybrid_rrf_reranker.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة توسيع الاستعلام (Query Expansion) وحساب MRR (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم لماذا يتجنب `RRF` مشكلة اختلاف مقياس الدرجات بين `BM25` و`Cosine`.
- [ ] التمييز بين سرعة المرحلة الأولى (`Bi-Encoder + BM25`) ودقة المرحلة الثانية (`Reranker`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-fine-tuning-peft-and-lora/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-hallucination-and-groundedness-tests/README.md)
