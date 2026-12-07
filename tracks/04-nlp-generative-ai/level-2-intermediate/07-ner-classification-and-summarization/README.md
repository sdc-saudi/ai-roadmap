[⬅️ المحطة السابقة](../06-transformer-nlp-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-llm-apis-and-structured-output/README.md)

---

# المحطة 07 — `NER, classification and summarization` | استخراج الكيانات والتصنيف والتلخيص

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/07-ner-classification-and-summarization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — خطوط معالجة اللغة المعتمدة على المحولات](../06-transformer-nlp-pipelines/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ner_classify_summarize.py`](examples/ner_classify_summarize.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تمثل ثلاث مهام أساسية العمود الفقري لمعالجة النصوص المؤسسية: **استخراج الكيانات المسماة (`NER`)** لاكتشاف الأشخاص والمنظمات والمواقع والتواريخ بصيغة `BIO`، **تصنيف النصوص (`Classification`)** لتوجيه المحتوى آلياً، و**التلخيص (`Summarization`)** لاختصار التقارير الطويلة دون فقدان الأفكار المحورية.
تجمع هذه المحطة المهام الثلاث في خط موحد يربط دمج مقاطع الكيانات (`Span Reconstruction`) وتصنيف المركز الشعاعي (`Centroid Classifier`) وخوارزمية **`TextRank`** القائمة على الرسوم البيانية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ترميز الكيانات بنظام **`BIO` (`Begin / Inside / Outside`)** وتجميع الرموز المتتالية في كيانات كاملة (`Entity Spans`).
2. بناء مصنّف نصوص معتمد على **مراكز الفئات (`Centroid Cosine Classifier`)** سريع وقابل للتفسير.
3. تنفيذ خوارزمية **`TextRank`** لبناء شبكة تشابه الجمل وحساب مركزية كل جملة بالتكرار (`PageRank`).
4. دمج المهام الثلاث في خط تحليل مستندات يخرج JSON موحداً للكيانات والموضوع والملخص.

---

## 3. الشرح المفاهيمي والتقني المركز

### تكامل المهام اللغوية الثلاث على المستند الواحد

```mermaid
flowchart LR
    DOC["Arabic/English Document"] --> NER["BIO Token Tagging -> Merge B/I Spans"]
    DOC --> CLF["Centroid Cosine Classifier -> Topic"]
    DOC --> SUM["Sentence Similarity Graph -> TextRank Top-K"]
    NER --> OUT["Structured Document Insights"]
    CLF --> OUT
    SUM --> OUT
```

### نظام ترميز BIO في استخراج الكيانات (`NER`)

| الرمز | المعنى | مثال: `"فريق سدايا في الرياض"` |
| :--- | :--- | :--- |
| **`O`** | خارج أي كيان (`Outside`) | `فريق` -> `O` |
| **`B-ORG`** | بداية اسم منظمة | `سدايا` -> `B-ORG` |
| **`I-ORG`** | استمرار الكيان نفسه (للأسماء المركبة) | كلمة ثانية تابعة للمنظمة |
| **`B-LOC`** | بداية اسم موقع جغرافي | `الرياض` -> `B-LOC` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تقييم `NER` على مستوى الرموز المفردة بدل الكيان الكامل | تبدو الدقة مرتفعة بسبب كثرة رموز `O` رغم قطع الأسماء المركبة | تقييم استخراج الكيانات بدقة تطابق النطاق (`Span`) الكامل (`B-X` مع كل `I-X`) |
| اختيار أول جملتين دائماً كملخص دون فحص الترابط | يتجاهل الملخص الجوهر إذا جاء في منتصف التقرير | استخدام `TextRank` أو `LLM Summarization` مع التحقق من التغطية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — الانتقال من النماذج التقليدية إلى معماريات المحولات (`Transformers`) والتوليد الموثق.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم واجهات النماذج اللغوية وتطبيقات `RAG` وتقييم المخرجات.

### ب) مصادر إضافية مختارة
- [Hugging Face NLP Course — Token Classification (NER)](https://huggingface.co/learn/nlp-course/chapter7/2) — تطبيق ترميز `BIO` ومعالجة تجزئة الكلمات الفرعية في `NER`.
- [Jurafsky & Martin — Sequence Labeling for NER (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — الأساس النظري لوسم التسلسلات واستخراج الكيانات المسماة.


### ج) شروحات فيديو مختارة (YouTube)
- [Prof. Ryan Ahmed — Hugging Face Tutorial for Beginners](https://www.youtube.com/watch?v=3xLTD5wSBEs) *(EN)* — *تطبيق التصنيف واستخراج الكيانات والتلخيص بالمحولات.*
- [StatQuest — Naive Bayes, Clearly Explained](https://www.youtube.com/watch?v=O2L2Uv9pdDA) *(EN)* — *أسس نماذج تصنيف النصوص وحساب درجات الثقة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك `NER` بصيغة `BIO` وتجميع الكيانات، ومصنّف `CentroidTextClassifier`، وخوارزمية `TextRank` على خبر تقني ثنائي اللغة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ner_classify_summarize.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — دعم الكيانات المركبة من كلمتين وتنويع ملخص TextRank (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم كيفية تحويل تسلسل `B-X / I-X / O` إلى كيانات بحدود بداية ونهاية.
- [ ] تتبع تحديث الدرجات في `TextRank` عبر مصفوفة التشابه بين الجمل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ner_classify_summarize.py`](examples/ner_classify_summarize.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-transformer-nlp-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-llm-apis-and-structured-output/README.md)
