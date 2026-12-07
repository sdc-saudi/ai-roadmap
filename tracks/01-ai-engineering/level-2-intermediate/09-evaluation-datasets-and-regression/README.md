[⬅️ المحطة السابقة](../08-rag-pipelines-and-citations/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-document-qa-rag-citations/README.md)

---

# المحطة 09 — `Evaluation datasets and regression` | مجموعات التقييم واختبارات التراجع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/09-evaluation-datasets-and-regression/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — خطوط RAG والاستشهادات](../08-rag-pipelines-and-citations/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في أنظمة الذكاء الاصطناعي، تحسين Prompt لإصلاح حالة واحدة قد يكسر 5 حالات كانت تعمل بالأمس! وهذا ما يُعرف باسم **التراجع (`Regression`)**.  
الحل الهندسي هو بناء **مجموعة تقييم ذهبية (`Golden Evaluation Dataset`)** تُقاس عليها مؤشرات الاسترجاع (`Hit@K`، و`Recall@K`، و`MRR`) وجودة المخرجات، ومقارنة الإصدار القديم (`v1`) مع الجديد (`v2`) آلياً عبر **بوابة تراجع (`Regression Gate`)** قبل اعتماد أي تعديل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مجموعة تقييم ذهبية مهيكلة (`query`، و`expected_doc_ids`، و`must_abstain`) تغطي الحالات الطبيعية والحدية.
2. حساب مقاييس الاسترجاع المعيارية من الصفر: **`Hit@K`**، و**`Recall@K`**، و**`MRR (Mean Reciprocal Rank)`**.
3. قياس دقة قرار الامتناع (`Abstention Accuracy`) وصحة الاستشهادات.
4. تطبيق بوابة قرار آلية (`v1` vs `v2 Regression Gate`) تمنع نشر تحديث يخفض `MRR` أو يكسر حالات الحظر.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة اختبار التراجع قبل اعتماد أي تعديل

```mermaid
flowchart LR
    GOLD["Golden Eval Set (20+ Cases)"] --> V1["Run v1 Baseline"]
    GOLD --> V2["Run v2 Candidate"]
    V1 --> CMP["Compare Hit@K, MRR, Abstention"]
    V2 --> CMP
    CMP --> GATE{"v2 ≥ v1 without drops?"}
    GATE -- "Yes" --> PASS["Promote v2"]
    GATE -- "No" --> BLOCK["Block Regression"]
```

### أبرز مقاييس تقييم الاسترجاع (Retrieval Metrics)

| المقياس | كيف يُحسب؟ | ماذا يكشف؟ |
| :--- | :--- | :--- |
| **`Hit@K`** | هل ظهر مستند صحيح واحد على الأقل ضمن أول `K` نتائج؟ | القدرة الأساسية للمسترجِع على جلب الدليل |
| **`Recall@K`** | عدد المستندات الصحيحة المسترجعة ÷ إجمالي الصحيحة المطلوبة | هل يغطي البحث جميع الوثائق اللازمة أم يلتقط جزءاً فقط؟ |
| **`MRR`** | متوسط مقلوب أول رتبة صحيحة (`1/rank`) | هل يظهر المصدر الصحيح في الترتيب الأول أم يتأخر للثالث؟ |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| التقييم بالعين على 3 أمثلة بعد تعديل الأمر (`Prompt`) | تسلل تراجعات خفية إلى الإنتاج | تثبيت حزمة تقييم آلية تُشغَّل عند كل تغيير |
| إغفال حالات «يجب أن يمتنع» داخل مجموعة الاختبار | يحقق النظام `Hit@K` عالياً لكنه يهلوس على الأسئلة خارج النطاق | تضمين `15%–25%` حالات `must_abstain=True` في كل Eval Set |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — وحدات تقييم المخرجات وبناء اختبارات الجودة المتكررة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تقييم أداء تطبيقات التوليد والاسترجاع.

### ب) مصادر إضافية مختارة
- [Evidently AI — How to Evaluate RAG Systems](https://www.evidentlyai.com/llm-guide/rag-evaluation) — دليل واضح لمقاييس الاسترجاع والتوليد.
- [OpenAI — Evals Design Guide](https://platform.openai.com/docs/guides/evals) — منهجية بناء مجموعات الاختبار الذهبية ومنع التراجع.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — RAG vs Fine-Tuning vs Prompt Engineering](https://www.youtube.com/watch?v=zYGDpG-pTho) *(EN)* — *معايير مقارنة أداء الأساليب المختلفة وتقييم المخرجات.*
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — *منهجية بناء مقاييس دقة كمية لقياس جودة الاستجابات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال أداة تقييم متكاملة (`rag_eval_harness.py`) تحسب `Hit@K` و`Recall@K` و`MRR` و`Abstention Accuracy`، وتقارن بين إصدارين (`v1` مقابل `v2` محسّن) عبر بوابة تراجع آلية.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/rag_eval_harness.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة حالتين اختباريتين وبوابة رفض التراجع (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم طريقة حساب `Hit@K` و`Recall@K` و`MRR` وتفسير دلالتها.
- [ ] تضمين حالات الامتناع ضمن مجموعة التقييم الذهبية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-rag-pipelines-and-citations/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-document-qa-rag-citations/README.md)
