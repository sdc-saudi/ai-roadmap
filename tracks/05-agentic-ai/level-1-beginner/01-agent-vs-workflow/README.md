[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-tool-function-calling/README.md)

---

# المحطة 01 — `Agent vs workflow` | الفرق بين الوكيل وسير العمل الثابت

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/01-agent-vs-workflow/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + APIs + LLM basics` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_vs_workflow.py`](examples/agent_vs_workflow.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أكبر خطأ معماري عند بناء تطبيقات النماذج اللغوية هو تحويل كل مهمة إلى **وكيل حر (`Autonomous Agent`)** حتى لو كانت خطواتها معروفة ومحددة مسبقاً!
في الواقع الإنتاجي، نميّز بين **سير العمل الثابت (`Deterministic Workflow`)** الذي يتبع مساراً برمجياً واضحاً بأعلى موثوقية وأقل تكلفة، وبين **الوكيل الذكي (`Agent`)** الذي يقرر خطواته وأدواته ديناميكياً عند غموض المسار وتعدد القفزات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز الدقيق بين **سير العمل الثابت (`Workflow`)** والوكيل التكراري (`ReAct Agent`) من حيث مسار التحكم.
2. بناء موجّه قرار (`Hybrid Router`) يختار أبسط معمارية موثوقة قبل اللجوء للوكلاء.
3. قياس المفاضلة بين الدقة، التكلفة (`Cost per Success`)، وزمن الاستجابة (`Latency`).
4. تحديد متى يفشل سير العمل الثابت وكيف يضبط سقف التكرار في الوكيل (`max_steps`).

---

## 3. الشرح المفاهيمي والتقني المركز

### مصفوفة القرار المعماري: متى سير عمل ومتى وكيل؟

```mermaid
flowchart TD
    IN["مهمة واردة (Task)"] --> Q{"هل الخطوات ثابتة ومعروفة مسبقاً؟"}
    Q -- "نعم (1-2 خطوات)" --> WF["Deterministic Workflow<br/>مسار محدد · تكلفة وزمن أقل"]
    Q -- "لا (بحث متعدد القفزات)" --> AG["ReAct Agent Loop<br/>Think -> Act -> Observe (max_steps)"]
    WF --> OUT["مخرج موثوق وقابل للتنبؤ"]
    AG --> OUT
```

### مقارنة هندسية بين سير العمل الثابت والوكيل

| المعيار | سير العمل الثابت (`Workflow`) | الوكيل الذكي (`Agent`) |
| :--- | :--- | :--- |
| **من يحدد المسار؟** | المهندس بالكود (`Control Flow` ثابت) | النموذج ديناميكياً حسب الملاحظات |
| **الموثوقية والتكلفة** | عالية جداً وتكلفة وزمن ثابتان | متغيرة وتحتاج سقف خطوات وميزانية |
| **الاستخدام الأمثل** | تصنيف، استخراج JSON، خطوات محددة | تحقيق متعدد الخطوات وتنسيق أدوات متغيرة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام وكيل لعملية استخراج بيانات بسيطة | تكلفة `3x–5x` وزمن أعلى مع احتمال فشل غير مبرر | استخدام سير عمل ثابت وإبقاء الوكيل للمهام المفتوحة |
| إطلاق حلقة وكيل بدون سقف خطوات (`max_steps`) | دوران لا نهائي واستنزاف رصيد واجهة البرمجة (`API`) | تحديد `max_steps` وإرجاع نتيجة منظمة عند الوصول للحد |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — التمهيد التأسيسي للفرق بين الأنظمة الوكيلة وسير العمل الخطي.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم تطبيقات LLM المنظمة واختيار التعقيد المناسب للمشكلة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المرجع الأهم للبدء بسير العمل البسيط قبل الوكلاء المعقدين.
- [OpenAI Platform — Production Best Practices](https://platform.openai.com/docs/guides/production-best-practices) — مبادئ التحكم في الاعتمادية والتكلفة في الأنظمة الإنتاجية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What is Agentic RAG?](https://www.youtube.com/watch?v=0z9_MhcYvcY) *(EN)* — *مقارنة واضحة بين سير العمل الثابت والوكيل القادر على التكيف.*
- [freeCodeCamp.org — LangChain Crash Course for Beginners](https://www.youtube.com/watch?v=lG7Uxts9SXs) *(EN)* — *تطبيق عملي لبناء تدفقات العمل والوكلاء.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن السكربت والدفتر ثلاث استراتيجيات (`Always Workflow` و`Always Agent` و`Hybrid Router`) على 8 مهام واقعية ويقيس نسبة النجاح ومتوسط الخطوات وتكلفة النجاح الواحد.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/agent_vs_workflow.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — توسيع موجّه القرار لاكتشاف تجاوز حد الخطوات ومقارنة الكفاءة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تحديد الفرق الجوهري في مسار التحكم بين `Workflow` و`Agent`.
- [ ] تطبيق `Hybrid Router` يحفظ الجودة ويخفض التكلفة والزمن.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/agent_vs_workflow.py`](examples/agent_vs_workflow.py) وإتمام [`assignment.md`](assignment.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-tool-function-calling/README.md)
