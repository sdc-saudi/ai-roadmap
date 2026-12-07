[⬅️ المحطة السابقة](../07-mcp-concepts-and-servers/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-human-in-the-loop-approvals/README.md)

---

# المحطة 08 — `Memory and retrieval` | الذاكرة والاسترجاع للوكلاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/08-memory-and-retrieval/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — مفاهيم وخوادم بروتوكول MCP](../07-mcp-concepts-and-servers/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_memory_store.py`](examples/agent_memory_store.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

كي يتعلم الوكيل من التجارب السابقة ولا يعيد سؤال المستخدم عن تفضيلاته في كل جلسة، يحتاج إلى **ذاكرة طويلة المدى (`Long-Term Memory`)** مقسّمة إلى **ذاكرة عرضية (`Episodic`: أحداث وحوادث سابقة)** و**ذاكرة دلالية (`Semantic`: حقائق وتفضيلات مستقرة)**.
ولأن التشابه النصي وحده قد يجلب ذكريات قديمة لم تعد صالحة، نجمع بين **تشابه TF-IDF الجيبي (`Cosine Similarity`)**، و**تلاشي الحداثة الأسي (`Recency Decay`)**، و**عزل المستأجرين (`User/Tenant Isolation`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين الذاكرة العرضية (`Episodic`) والذاكرة الدلالية (`Semantic`) في الوكلاء.
2. حساب الاسترجاع الهجين باستخدام `TF-IDF Cosine` مع عامل اضمحلال الحداثة (`exp(-lambda * age_days)`).
3. فرض عزل البيانات حسب `user_id` قبل أي حساب تشابه لمنع تسرب الذكريات بين المستخدمين.
4. دعم الاستعلام العربي والإنجليزي عبر تقسيم رموز ثنائي اللغة (`TOKEN_RE`).

---

## 3. الشرح المفاهيمي والتقني المركز

### خط الاسترجاع الهجين للذاكرة مع عزل المستخدمين

```mermaid
flowchart LR
    Q["Query + user_id + kind"] --> FILT["1. Tenant & Kind Filter<br/>(user_id == target)"]
    FILT --> TFIDF["2. TF-IDF Cosine Similarity"]
    TFIDF --> DEC["3. Recency Decay & Importance<br/>exp(-ln(2)/half_life * age_days)"]
    DEC --> TOP["4. Top-K Ranked Memories"]
```

### أنواع الذاكرة في الأنظمة الوكيلة

| نوع الذاكرة | ماذا تخزن؟ | مثال عملي |
| :--- | :--- | :--- |
| **`Working Memory`** | حالة الجلسة الحالية والسياق النشط | `ticket_id=INC-404` في الجلسة المفتوحة |
| **`Episodic Memory`** | تجارب وأحداث زمنية سابقة | حل عطل Redis الأسبوع الماضي بطريقة X |
| **`Semantic Memory`** | حقائق وتفضيلات طويلة العمر | يفضل العميل الملخصات العربية وعملة SAR |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| البحث في جميع الذكريات ثم تصفية `user_id` بعد الترتيب | قد يؤثر قاموس IDF أو يعرض نتائج فارغة أو يسرّب بيانات عند خطأ برمجي | التصفية الصارمة على `user_id` كخطوة أولى قبل بناء المتجهات |
| إعطاء الذاكرة القديمة الوزن نفسه للذاكرة الحديثة | يتبع الوكيل سياسة أو بنية قديمة متوقفة | تطبيق عامل تلاشي الحداثة (`Recency Decay`) مع نصف عمر مناسب |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — استراتيجيات تزويد الوكيل بذاكرة طويلة المدى واسترجاعها انتقائياً.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — الربط بين الاسترجاع الدلالي وسياق الوكيل لتحسين دقة القرارات.

### ب) مصادر إضافية مختارة
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — أساليب تحسين دمج المعلومات المسترجعة في سياق النموذج.
- [Qdrant — Payload Filtering & Multi-Tenancy](https://qdrant.tech/documentation/concepts/filtering/) — مبادئ عزل البيانات وتصفيتها حسب المستخدم قبل الترتيب.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Skills vs MCP vs RAG vs Memory](https://www.youtube.com/watch?v=X4FVEEegCbk) *(EN)* — *الفرق بين الذاكرة طويلة المدى والاسترجاع الفوري للوكلاء.*
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — *دمج قواعد المعرفة واسترجاعها داخل بيئة MCP.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال مخزن ذاكرة هجين (`Episodic + Semantic`) بمكتبات Python القياسية، مثبّتاً تفوق الحدث الأحدث والأقرب وتطبيق عزل المستخدمين الصارم.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/agent_memory_store.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة دالة نسيان للذكريات المنتهية الصلاحية واختبار أولوية الحداثة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين الذاكرة العرضية والدلالية والذاكرة العاملة.
- [ ] تطبيق الاسترجاع الموزون بمعامل `TF-IDF` والحداثة وعزل المستأجرين.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/agent_memory_store.py`](examples/agent_memory_store.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-mcp-concepts-and-servers/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-human-in-the-loop-approvals/README.md)
