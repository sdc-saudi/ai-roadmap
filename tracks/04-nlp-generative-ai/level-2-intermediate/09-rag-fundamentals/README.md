[⬅️ المحطة السابقة](../08-llm-apis-and-structured-output/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-generation-evaluation/README.md)

---

# المحطة 09 — `RAG fundamentals` | أساسيات التوليد المعزز بالاسترجاع (RAG)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/09-rag-fundamentals/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — واجهات النماذج اللغوية والمخرجات المهيكلة](../08-llm-apis-and-structured-output/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/grounded_rag_engine.py`](examples/grounded_rag_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تمتلك النماذج اللغوية معرفة عامة مجمدة عند تاريخ تدريبها، ولا تعرف وثائق شركتك أو سياساتك المحدثة؛ وإذا سُئلت عنها قد تؤلف إجابات مقنعة لكنها خاطئة (**هلوسة**).
يحُل نظام **التوليد المعزز بالاسترجاع (`RAG — Retrieval-Augmented Generation`)** هذه المشكلة عبر ثلاث مراحل منضبطة: تقطيع المستندات بتداخل يحفظ السياق، استرجاع المقاطع ذات الصلة، وتوليد إجابة مقيّدة بالاستشهادات `[doc_id]` مع بوابة امتناع آمنة عند غياب الدليل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مُقطّع نصوص متداخل (`Overlapping Chunker`) يحفظ `doc_id` ورقم المقطع دون قص المعنى عند الحدود.
2. فهرسة المقاطع واسترجاع أعلى `Top-K` نتائج باستخدام تشابه المتجهات.
3. تطبيق **بوابة الامتناع الآمن (`Abstention Threshold`)** لمنع الإجابة عند انخفاض تشابه الاسترجاع.
4. فرض الاستشهاد الصريح `[doc_id]` والتحقق برمجياً من أن كل مصدر مذكور قد استُرجع فعلاً.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية نظام RAG الموثق (Grounded RAG)

```mermaid
flowchart LR
    DOCS["Knowledge Docs"] --> CHK["Overlapping Chunker<br/>(chunk_size + overlap)"]
    CHK --> IDX["Vector Index (Chunk + doc_id)"]
    Q["User Question"] --> RET["Top-K Retriever"]
    IDX --> RET
    RET --> GATE{"Max Similarity >= Threshold?"}
    GATE -- "No" --> ABS["Safe Abstention"]
    GATE -- "Yes" --> GEN["Grounded Answer + [doc_id] Verification"]
```

### أهمية التداخل (`Chunk Overlap`) والامتناع (`Abstention`)
- **التداخل بين المقاطع:** إذا وقعت الإجابة عبر آخر جملتين في المقطع `c1` وأول جملة في `c2`، يضمن التداخل (`15%–25%`) عدم ضياع الربط الدلالي.
- **بوابة الثقة (`min_similarity`):** إرسال مقاطع غير ذات صلة للنموذج أسوأ من الامتناع؛ لأنه يجبر النموذج على التلفيق من سياق خاطئ.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تقطيع المستندات بمقاطع ضخمة جداً (`2000+` كلمة) أو متناهية الصغر (`20` كلمة) | إما ضياع دقة البحث أو انقطاع السياق تماماً | اختبار أحجام متوازنة (`250–500` رمز) مع تداخل `15%–20%` |
| قبول أرقام استشهاد يكتبها النموذج دون فحصها برمجياً | يختلق النموذج مرجعاً مثل `[DOC-99]` غير موجود | التحقق أن مجموعة المراجع المستخرجة جزء من `retrieved_doc_ids` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) — الدورة المتخصصة في معمارية `RAG` وتقطيع المستندات وتقليل الهلوسة.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — المبادئ التطبيقية لخطوط المعالجة العصبية والاسترجاع والتقييم.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم واجهات النماذج اللغوية وتطبيقات `RAG` وتقييم المخرجات.

### ب) مصادر إضافية مختارة
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — منهجية تحسين تقطيع السياق ورفع دقة الاسترجاع في أنظمة RAG.
- [Pinecone — Retrieval Augmented Generation Guide](https://www.pinecone.io/learn/retrieval-augmented-generation/) — مرجع عملي لبناء خط الفهرسة والاسترجاع الدلالي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Vector Search RAG Tutorial](https://www.youtube.com/watch?v=JEBDfGqrAUA) *(EN)* — *تطبيق عملي لبناء نظام RAG يربط النموذج بملفاتك.*
- [Schovia — Vector Databases Explained Simply](https://www.youtube.com/watch?v=CmkNyA5lGTc) *(EN)* — *كيف تدعم قواعد البيانات المتجهية مرحلة الاسترجاع.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك `GroundedRAGEngine` يقطّع الوثائق بتداخل، ويسترجع المقاطع الموثّقة برمز المصدر `[doc_id]`، ويمتنع تلقائياً على الأسئلة الخارجة عن قاعدة المعرفة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/grounded_rag_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — كشف الاستشهادات المزيفة ومعايرة عتبة الامتناع (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم كيف يحفظ `overlap` الجمل الواقعة على حدود المقاطع.
- [ ] التحقق من تفعيل الامتناع الآمن عندما يكون التشابه أقل من `min_similarity`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/grounded_rag_engine.py`](examples/grounded_rag_engine.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-llm-apis-and-structured-output/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-generation-evaluation/README.md)
