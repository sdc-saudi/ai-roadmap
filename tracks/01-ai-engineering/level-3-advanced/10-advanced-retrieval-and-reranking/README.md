[⬅️ مشروع المستوى المتوسط](../../level-2-intermediate/project-document-qa-rag-citations/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../11-multimodal-integrations/README.md)

---

# المحطة 10 — `Advanced retrieval & reranking` | الاسترجاع المتقدم وإعادة الترتيب

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/10-advanced-retrieval-and-reranking/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتوسط — المحطات `05`–`09`](../../level-2-intermediate/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

البحث الدلالي (`Vector Search`) قد يفوّت أسماء الرموز البرمجية الدقيقة مثل `GH-300` أو `HTTP 429`، بينما البحث بالكلمات (`BM25`) يفوّت المرادفات!  
يجمع **الاسترجاع الهجين (`Hybrid Search`)** بين المسارين، ويدمج نتائجهما عبر معادلة **دمج الرتب المتبادل (`Reciprocal Rank Fusion — RRF`)**، ثم يمرر أعلى المرشحين إلى **مُعيد الترتيب (`Reranker`)** الذي يرفع الوثائق الأدق إلى القمة لزيادة `MRR` دون تضخيم سياق النموذج.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ البحث اللفظي (`BM25`) من الصفر وفهم دوره في التقاط الأكواد والمصطلحات الحرفية.
2. دمج نتائج `BM25` و`Vector Search` بمعادلة **RRF** بدون الحاجة لمعايرة درجات المسافة المختلفة بينهما.
3. تطبيق مرحلة **إعادة الترتيب (`Reranking`)** على أعلى `N` مرشحين لانتقاء أفضل `Top-K`.
4. قياس التحسن الفعلي في `MRR` بعد تطبيق الدمج الهجين وإعادة الترتيب.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية البحث الهجين ثنائي المراحل (Two-Stage Retrieval)

```mermaid
flowchart LR
    Q["User Query"] --> BM25["BM25 Lexical Search<br/>(أكواد وأسماء حرفية)"]
    Q --> VEC["Vector / Semantic Search<br/>(معنى ومرادفات)"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    VEC --> RRF
    RRF --> RERANK["Stage 2: Cross-Feature Reranker"]
    RERANK --> TOPK["Top-K High-Precision Context"]
```

$$\text{RRF}(d) = \sum_{r \in \text{Rankers}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| جمع درجة `BM25` الخام (`~14.5`) مع درجة `Cosine` (`~0.82`) مباشرة | تطغى أرقام `BM25` تماماً وتُلغي البحث الدلالي | استخدام **RRF** المبني على الترتيب (`Rank`) أو تطبيع الدرجات |
| تمرير `1,000` وثيقة إلى Reranker ثقيل | ارتفاع زمن الاستجابة (`Latency`) لعدة ثوانٍ | قصر Reranking على أعلى `10–30` مرشحاً فقط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) — فصول Hybrid Search, RRF, and Cross-Encoder Reranking.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تحسين جودة الاسترجاع لتطبيقات RAG.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تقييم مخرجات خط الاسترجاع.

### ب) مصادر إضافية مختارة
- [Cormacks et al. — Reciprocal Rank Fusion Paper Summary & Elasticsearch RRF Docs](https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html) — شرح واضح لمعادلة `RRF` والثابت `k=60`.
- [Cohere / BGE Rerankers Overview](https://docs.cohere.com/docs/rerank-2) — كيف ترفع طبقة `Cross-Encoder` دقة `Top-3`.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تحسين دقة الاسترجاع عبر البحث الهجين وإعادة الترتيب.*
- [Elastic — How Model Context Protocol Works with RAG](https://www.youtube.com/watch?v=twlL3szE38s) *(EN)* — *استراتيجيات دمج محركات البحث المتقدمة مع النماذج اللغوية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك `BM25` خالصاً، ومحركاً دلالياً، ودمج `RRF`، ثم مُعيد ترتيب يرفع التغطية والترتيب (`MRR`) على مجموعة استعلامات تحتوي على أكواد دقيقة ومرادفات عربية.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/hybrid_rrf_reranker.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة وثيقة `D5` وضبط أوزان `rrf_fuse()` لترتيب رموز الأعطال (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم نقاط قوة وضعف كل من `BM25` و`Vector Search` وسبب الدمج بينهما.
- [ ] حساب دمج `RRF` وفهم دور المرحلة الثانية (`Reranker`) في رفع `MRR`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/hybrid_rrf_reranker.py`](examples/hybrid_rrf_reranker.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ مشروع المستوى المتوسط](../../level-2-intermediate/project-document-qa-rag-citations/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../11-multimodal-integrations/README.md)
