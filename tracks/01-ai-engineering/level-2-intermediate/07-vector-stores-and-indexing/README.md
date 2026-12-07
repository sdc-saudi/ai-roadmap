[⬅️ المحطة السابقة](../06-embeddings-and-semantic-search/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-rag-pipelines-and-citations/README.md)

---

# المحطة 07 — `Vector stores and indexing` | مخازن المتجهات والفهرسة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/07-vector-stores-and-indexing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — التمثيلات الدلالية والبحث الدلالي](../06-embeddings-and-semantic-search/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mini_vector_store.py`](examples/mini_vector_store.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في أنظمة الإنتاج، لا يتسع مستند كامل من 80 صفحة داخل نافذة السياق، ولا يكفي مسح جميع المتجهات عشوائياً عند كل سؤال.  
يقوم مهندس الذكاء الاصطناعي بتقطيع المستندات إلى **مقاطع متداخلة (`Overlapping Chunks`)**، وحفظها مع **البيانات الوصفية (`Metadata`)** داخل **مخزن متجهات (`Vector Store`)** يدعم الفهرسة السريعة (`HNSW / IVF`)، والتحديث والحذف (`Upsert / Delete`)، والتصفية المسبقة حسب القسم أو الصلاحية (`Pre-filtering`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق تقطيع المستندات بمقاطع متداخلة (`Chunking with Overlap`) لمنع انقطاع الجمل والمعاني على الحدود.
2. بناء مخزن متجهات يدعم `upsert` و`delete` والحفظ على القرص (`JSON Persistence`) وإعادة التحميل.
3. تطبيق التصفية بالبيانات الوصفية (`Metadata Filtering` مثل `track="ai-engineering"` أو `year>=2026`) قبل ترتيب النتائج.
4. فهم الفارق العملي بين البحث الدقيق (`Flat / Exact`) والبحث التقريبي المفهرس (`ANN — HNSW`) من حيث السرعة والدقة (`Recall`).

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة حياة الفهرسة والاستعلام داخل مخزن المتجهات

```mermaid
flowchart LR
    DOC["Document (Markdown/PDF)"] --> CHK["Overlapping Chunker<br/>(size + overlap)"]
    CHK --> META["Attach Metadata<br/>(doc_id, category, updated_at)"]
    META --> VS["Vector Store Index<br/>(Upsert / Persist)"]
    Q["Query + Metadata Filter"] --> FILTER["1. Pre-filter by Metadata"]
    FILTER --> SCORE["2. Rank Top-K Vectors"]
```

### مقارنة استراتيجيات البحث والفهرسة

| نوع الفهرس | الدقة (`Recall`) | زمن الاستجابة | متى يُستخدم؟ |
| :--- | :---: | :--- | :--- |
| **Flat (Exact Cosine)** | 100% | ممتاز حتى ~50 ألف مقطع | مجموعات صغيرة/متوسطة أو اختبارات التقييم الذهبية |
| **HNSW (Approximate NN)** | 95%–99% | ميلي ثانية لملايين المتجهات | الإنتاج واسع النطاق (`Qdrant`، و`pgvector`، و`FAISS`) |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تقطيع المستندات دون تداخل (`overlap=0`) | تنقسم الإجابة بين مقطعين ويفقد الاسترجاع السياق | إبقاء تداخل `10%–20%` (مثلاً `chunk_size=120` كلمة، `overlap=20`) |
| تصفية النتائج عبر `Metadata` **بعد** جلب `Top-K` (`Post-filtering`) | قد تعود 0 نتائج رغم وجود وثائق مطابقة! | تصفية الوثائق **قبل** الترتيب (`Pre-filtering`) أو توسيع مرشحي البحث |
| إهمال تحديث/حذف المقاطع القديمة عند تعديل المستند | يرجع النموذج معلومات منسوخة ومتضاربة! | ربط كل مقطع بمعرّف `doc_id` وحذف مقاطعه القديمة قبل التحديث (`Upsert`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) — وحدات Chunking, Vector Databases, and Indexing.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — شرح بناء مخازن البحث في تطبيقات التوليد.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تنظيم سياق الإدخال وتمرير أجزاء المستندات.

### ب) مصادر إضافية مختارة
- [Pinecone — Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/) — مقارنة عملية لأحجام المقاطع وتأثيرها على الاسترجاع.
- [Qdrant — Vector Search & Filtering Guide](https://qdrant.tech/documentation/concepts/filtering/) — شرح ممتاز لتفادي فخ التصفية اللاحقة (`Post-filtering`).


### ج) شروحات فيديو مختارة (YouTube)
- [Schovia — Vector Databases Explained Simply](https://www.youtube.com/watch?v=CmkNyA5lGTc) *(EN)* — *كيف تعمل قواعد البيانات المتجهية وفهارس البحث التقريبي.*
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *مقارنة مخازن المتجهات وبناء الفهارس للتطبيقات الإنتاجية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مخزن متجهات متكاملاً على الذاكرة والقرص (`MiniVectorStore`) يشمل التقطيع المتداخل (`chunk_text`)، و`upsert`، و`delete_by_doc_id`، والحفظ/التحميل بصيغة JSON، والبحث الدلالي مع تصفية مسبقة عبر البيانات الوصفية (`Metadata`).

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/mini_vector_store.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تقطيع نص طويل والتحقق من حذف المقاطع المتقادمة بعد التحديث (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم أثر حجم المقطع (`chunk_size`) ونسبة التداخل (`overlap`) على جودة الاسترجاع.
- [ ] التمييز بين `Pre-filtering` و`Post-filtering` وضمان تحديث المستندات دون ترك مقاطع قديمة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/mini_vector_store.py`](examples/mini_vector_store.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-embeddings-and-semantic-search/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-rag-pipelines-and-citations/README.md)
