[⬅️ المحطة السابقة](../07-vector-stores-and-indexing/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-evaluation-datasets-and-regression/README.md)

---

# المحطة 08 — `RAG pipelines and citations` | خطوط التوليد المعزز بالاسترجاع والاستشهادات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/08-rag-pipelines-and-citations/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — مخازن المتجهات والفهرسة](../07-vector-stores-and-indexing/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/grounded_rag_pipeline.py`](examples/grounded_rag_pipeline.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

استرجاع المقاطع وحدها لا يكفي؛ القيمة الهندسية لنظام **RAG (Retrieval-Augmented Generation)** تظهر عندما **يلتزم النموذج بالمصادر المسترجعة فقط (`Grounding`)**، ويضع **استشهادات موثقة (`[1]`، و`[2]`)** أمام كل معلومة، والأهم: **يمتنع عن التأليف (`Abstention`)** عندما لا تحمل المصادر إجابة السؤال!  
هذه الآلية هي الخط الفاصل بين مساعد معرفي موثوق وبين نظام يهلوس معلومات قانونية أو تقنية خطيرة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء خط **RAG** كامل: استعلام ← استرجاع `Top-K` ← تنسيق السياق المرقّم ← توليد مقيّد ← توثيق الاستشهادات.
2. تطبيق بوابة الامتناع (`Abstention Gate`) بالاعتماد على عتبة التشابه (`min_similarity`) قبل توليد الإجابة.
3. التحقق البرمجي من صحة الاستشهادات (`Citation Verification`): التأكد من أن كل رقم `[i]` في الإجابة يشير فعلاً إلى مصدر مسترجع صالح.
4. تصميم استجابة مهذبة وواضحة للمستخدم عند غياب الدليل في قاعدة المعرفة.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط التوليد المعزز بالاسترجاع مع بوابة الامتناع والتحقق

```mermaid
flowchart LR
    Q["User Question"] --> RET["Retrieve Top-K Chunks"]
    RET --> GATE{"أعلى تشابه ≥ Threshold?"}
    GATE -- "No" --> ABSTAIN["امتنع بأدب: المعلومة غير متوفرة في المصادر"]
    GATE -- "Yes" --> GEN["توليد الإجابة مقيدة بالسياق [1] [2]"]
    GEN --> VER["التحقق من أرقام الاستشهادات"]
    VER --> OUT["Grounded Answer + Source List"]
```

### مكونات الإجابة الموثّقة (Grounded Response Contract)
- **`answer`:** نص الإجابة متضمناً إشارات مرجعية مثل `[1]` أو `[2]`.
- **`citations`:** قائمة المعرّفات والمصادر الفعلية المقابلة للأرقام.
- **`abstained`:** قيمة منطقية (`True/False`) توضح هل امتنع النظام لعدم كفاية الأدلة.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الهندسي الصحيح |
| :--- | :--- | :--- |
| إجبار النموذج على الإجابة حتى عندما تعود نتائج ضعيفة التشابه | يهلوس النموذج مستخدماً ذاكرته التدريبية لا المستندات! | فرض عتبة تشابه دنيا + تعليمات صريحة بالامتناع عند نقص الدليل |
| قبول أرقام استشهادات مثل `[5]` بينما المسترجع `3` مقاطع فقط | روابط استشهاد وهمية تفقد ثقة المستخدم فوراً | التحقق برمجياً (`verify_citations`) من وجود كل `[i]` ضمن نطاق المصادر المسترجعة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Retrieval Augmented Generation — DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation) — هندسة أنظمة RAG وتقليل الهلوسة والاستشهاد بالمصادر.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — فصل Building RAG Applications.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — فصل التحقق من الإجابات قبل عرضها للمستخدم.

### ب) مصادر إضافية مختارة
- [Anthropic — Contextual Retrieval & Grounding](https://www.anthropic.com/news/contextual-retrieval) — تقنيات عملية لتحسين دقة الاسترجاع والالتزام بالسياق.
- [Pinecone — Retrieval Augmented Generation Overview](https://www.pinecone.io/learn/retrieval-augmented-generation/) — مراجعة شاملة لمكونات نظام `RAG`.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تصميم خطوط الاسترجاع والتوليد مع توثيق المصادر.*
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN)* — *دور التوثيق المرجعي في تقليص الهلوسة النصية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال خط `GroundedRAGPipeline` كامل: يسترجع المقاطع، يفعّل بوابة الامتناع على الأسئلة خارج النطاق، يولّد إجابة مرجعية موثقة بالأرقام `[1]` و`[2]`، ويتحقق برمجياً من أن جميع الاستشهادات صالحة.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/grounded_rag_pipeline.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار رفض الاستشهاد الوهمي وتعديل عتبة الامتناع (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلية الامتناع (`Abstention`) وأهميتها في منع الهلوسة.
- [ ] التحقق البرمجي من مطابقة أرقام الاستشهاد `[1]` مع قائمة المصادر المسترجعة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/grounded_rag_pipeline.py`](examples/grounded_rag_pipeline.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-vector-stores-and-indexing/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-evaluation-datasets-and-regression/README.md)
