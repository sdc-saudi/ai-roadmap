[⬅️ المحطة السابقة](../../level-2-intermediate/10-agent-test-cases/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-long-running-agents-and-recovery/README.md)

---

# المحطة 11 — `Multi-agent coordination` | تنسيق الوكلاء المتعددين

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/11-multi-agent-coordination/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 10 — حالات اختبار الوكلاء](../../level-2-intermediate/10-agent-test-cases/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما تتطلب المهمة مهارات متمايزة (بحث وتلخيص، كتابة كود، ومراجعة أمنية مستقلة)، يسهُل تقسيم العمل عبر **وكلاء متخصصين (`Specialist Agents`)** ينسّق بينهم **مشرف (`Supervisor`)** عبر رسائل تسليم مهيكلة (`HandoffMessage`).
السر الهندسي في الأنظمة متعددة الوكلاء هو إبقاء بروتوكول التسليم صريحاً وحصر جولات المراجعة والإصلاح في سقف محدد (`max_rounds`) لمنع حلقات الجدال اللانهائي بين المبرمج والمراجع.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم معمارية `Supervisor + Specialists` (`Researcher`، `Coder`، `Reviewer`) بمسؤوليات معزولة.
2. تعريف عقد تسليم مهيكل (`HandoffMessage`) يوضح المرسل والمستقبل ورقم الجولة والحمولة.
3. بناء حلقة مراجعة وتصحيح مقيدة بعدد جولات أقصى (`max_rounds`).
4. التصعيد المنضبط (`escalated_max_rounds`) إذا فشل الفريق في استيفاء المعايير ضمن السقف.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التنسيق والتسليم بين المشرف والوكلاء المتخصصين

```mermaid
flowchart TD
    SUP["Supervisor Coordinator"] -->|"1. Goal"| RES["Researcher Agent"]
    RES -->|"2. Structured Notes"| SUP
    SUP -->|"3. Notes + Feedback"| COD["Coder Agent"]
    COD -->|"4. Code Draft"| SUP
    SUP -->|"5. Review Request"| REV["Reviewer Agent"]
    REV --> OK{"Approved?"}
    OK -- "Yes" --> DONE["Completed Deliverable"]
    OK -- "No & round < max_rounds" --> SUP
    OK -- "No & round == max_rounds" --> ESC["Escalate to Human"]
```

### مقارنة أنماط تنسيق الوكلاء المتعددين

| النمط | آلية التواصل | متى نختاره؟ |
| :--- | :--- | :--- |
| **`Supervisor-Workers`** | توجيه مركزي عبر مشرف | عند الحاجة لتتبع واضح وتدقيق منظم |
| **`Sequential Pipeline`** | تمرير مباشر من وكيل للتالي | في سلاسل ثابتة بدون حلقات مراجعة |
| **`Evaluator-Optimizer`** | منفذ + مراجع في حلقة محدودة | عند تحسين جودة مخرجات كتابية أو برمجية |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترك وكيلين يتحاوران في حلقة حرة بدون `max_rounds` | جدال لا ينتهي واستهلاك هائل للرموز | تحديد `max_rounds` صارم وإرجاع حالة تصعيد واضحة |
| إغراق الوكيل المتخصص بكامل سجل المحادثة بدلاً من `HandoffMessage` مركّز | تشويش النموذج وتضخم الرموز بلا فائدة | تمرير الحقول اللازمة فقط لدور الوكيل المستلم |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — تقسيم الأدوار والتعاون المنظم بين عدة وكلاء متخصصين.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — إدارة التسليمات وحلقات المراجعة في المهام المركبة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — شرح أنماط Orchestrator-Workers وEvaluator-Optimizer.
- [OpenAI Platform — Function Calling & Multi-Step Flows](https://platform.openai.com/docs/guides/function-calling) — تمرير نتائج مهام متخصصة ضمن رسائل منظمة.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *تنسيق العمل بين عدة وكلاء متخصصين بقيادة مشرف.*
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *توزيع الأدوار وتسليم المهام في الأنظمة متعددة الوكلاء.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال منسّق `SupervisorCoordinator` يدير ثلاثة وكلاء (`Researcher`، `Coder`، `Reviewer`) مع جولة إصلاح تلقائية ثم اختبار تصعيد عند تجاوز سقف الجولات.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/multi_agent_supervisor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة وكيل فحص اختبارات وتوثيق الحوار في سجل التسليمات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تصميم أدوار معزولة برسائل `HandoffMessage` واضحة.
- [ ] فرض حد `max_rounds` والتصعيد عند عدم التوافق.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-agent-test-cases/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-long-running-agents-and-recovery/README.md)
