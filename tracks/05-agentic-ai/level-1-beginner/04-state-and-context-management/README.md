[⬅️ المحطة السابقة](../03-apis-and-json-schemas/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-single-agent-mini-workflow/README.md)

---

# المحطة 04 — `State and context management` | إدارة الحالة والسياق

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/04-state-and-context-management/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — واجهات البرمجة ومخططات JSON](../03-apis-and-json-schemas/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/state_context_manager.py`](examples/state_context_manager.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

مع تعدد خطوات الوكيل ومخرجات الأدوات الطويلة، تتضخم نافذة السياق بسرعة؛ وإذا تركت تتجاوز السقف فإما أن ينهار الطلب أو تفقد المعلومات الحرجة عند القص العشوائي (`Naive Truncation`).
الحل الاحترافي هو فصل **الحالة المهيكلة (`Scratchpad / Working Memory`)** للحقائق الثابتة مثل المعرفات والقيود، عن **نافذة الرسائل المضغوطة (`Sliding-Window Compaction`)** التي تلخّص الخطوات القديمة وتُبقي آخر الملاحظات كاملة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم كائن `AgentState` يفصل بين التعليمات المثبتة، سجل الحقائق (`Scratchpad`)، وتاريخ المحادثة.
2. بناء آلية **ضغط النافذة المنزلقة (`Sliding-Window Compaction`)** عند تجاوز حد الرموز (`max_tokens`).
3. حماية الحقائق الحرجة (مثل `ticket_id` و`region`) من الضياع أثناء تلخيص المحادثات الطويلة.
4. تقدير الرموز بدقة متوازنة للنصوص العربية والإنجليزية.

---

## 3. الشرح المفاهيمي والتقني المركز

### تنظيم الذاكرة العاملة وضغط السياق داخل AgentState

```mermaid
flowchart TB
    NEW["رسالة أو نتيجة أداة جديدة"] --> EST["فحص إجمالي الرموز (total_tokens)"]
    EST --> CHK{"هل تجاوز max_tokens؟"}
    CHK -- "لا" --> RENDER["بناء نافذة الإرسال للنموذج"]
    CHK -- "نعم" --> COMP["تلخيص أقدم الرسائل في compacted_summary<br/>مع الإبقاء على Pinned Facts + آخر N رسائل"]
    COMP --> EST
```

### طبقات الحالة داخل نافذة الوكيل

| الطبقة | المدة والمكان | ما الذي يُحفظ فيها؟ |
| :--- | :--- | :--- |
| **`system_prompt`** | مثبتة دائماً في الأعلى | دور الوكيل، قواعد السلامة، وحدود الصلاحية |
| **`scratchpad`** | قاموس مهيكل ثابت | المعرفات الحرجة، حالة التحقق، وقيود المستخدم |
| **`compacted_summary` + `messages`** | نافذة منزلقة بسقف رموز | ملخص الخطوات القديمة + آخر `K` تفاعلات تفصيلية |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| قص أقدم الرسائل مباشرة (`pop(0)`) دون نقل الحقائق منها | ينسى الوكيل رقم الطلب أو قيد المستخدم في الخطوة السادسة | حفظ الحقائق المؤكدة في `scratchpad` قبل تلخيص أو حذف أي رسالة |
| إدخال مخرجات أدوات ضخمة (`50KB` سجلات) في التاريخ الخام | يستنفد الميزانية ويطغى على تعليمات النظام | ضغط السياق وتخزين ملخص مركز للملاحظات السابقة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — إدارة الذاكرة القصيرة وحالة التنفيذ عبر دورات عمل الوكيل.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — التحكم في نافذة السياق وحدود الرموز في المحادثات متعددة الخطوات.

### ب) مصادر إضافية مختارة
- [Anthropic Docs — Context Windows](https://docs.anthropic.com/en/docs/build-with-claude/context-windows) — توضيح عملي لكيفية عمل نافذة السياق وإدارة امتلائها.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إرشادات الحفاظ على سياق نظيف ومضغوط بين خطوات الوكيل.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *إدارة حالة المحادثة والسياق عبر رسم التدفق في LangGraph.*
- [IBM Technology — Skills vs MCP vs RAG vs Memory](https://www.youtube.com/watch?v=X4FVEEegCbk) *(EN)* — *كيف ينسّق الوكيل السياق والذاكرة والأدوات معاً.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت كائن `AgentState` بسقف رموز صارم ويشغّل سيناريو تشخيص عطل عربي/إنجليزي من 6 رسائل، مثبّتاً بقاء `ticket_id` و`region` بعد ضغط السياق.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/state_context_manager.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة تقليم للملاحظات الطويلة وتوثيق عدد الرموز بعد كل دورة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فصل الحقائق المثبتة (`scratchpad`) عن سجل الرسائل المتغير.
- [ ] ضبط نافذة السياق آلياً ضمن `max_tokens` دون فقدان الهوية أو السياق الأساسي.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/state_context_manager.py`](examples/state_context_manager.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-apis-and-json-schemas/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-single-agent-mini-workflow/README.md)
