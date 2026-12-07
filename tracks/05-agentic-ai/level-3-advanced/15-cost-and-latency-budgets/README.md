[⬅️ المحطة السابقة](../14-prompt-injection-and-tool-security/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-multi-agent-workflow-tracing-tests/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-reliable-production-orchestration/README.md)

---

# المحطة 15 — `Cost and latency budgets` | ميزانيات التكلفة وزمن الاستجابة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/15-cost-and-latency-budgets/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — حقن الأوامر وأمن الأدوات](../14-prompt-injection-and-tool-security/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/budget_controller.py`](examples/budget_controller.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

بدون ميزانية حتمية لكل تشغيل (`Per-Run Budget`)، قد يتحول طلب واحد معقد إلى 20 استدعاءً متسلسلاً بنموذج `Pro` بتكلفة عالية وزمن استجابة يطرد المستخدم!
يدمج **متحكم الميزانية (`Budget Controller`)** أربعة حدود صلبة (**الخطوات، الرموز، التكلفة، والزمن**) مع عتبة ناعمة (`75%`) تخفّض النموذج تلقائياً من `Pro` إلى `Mini` لإتمام المهمة بأقل تكلفة وزمن قبل الوصول للسقف النهائي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق متحكم ميزانية رباعي الأبعاد (`max_steps`، `max_tokens`، `max_cost_usd`، `max_latency_ms`).
2. تخفيض فئة النموذج تلقائياً (`pro -> mini`) عند بلوغ عتبة `75%` من أي مورد.
3. الإيقاف اللطيف (`graceful_budget_stop`) مع إرجاع المنجز الجزئي عند بلوغ السقف.
4. تسجيل أثر الاستهلاك خطوة بخطوة للمراقبة والحوكمة المالية (`FinOps`).

---

## 3. الشرح المفاهيمي والتقني المركز

### منطق التحويل التلقائي والحد الصلب في متحكم الميزانية

```mermaid
flowchart TD
    ST["Next Agent Step"] --> CHK{"أي حد وصل 100%؟"}
    CHK -- "نعم" --> STOP["Graceful Budget Stop<br/>Return Partial Progress"]
    CHK -- "لا" --> SOFT{"أعلى نسبة استهلاك >= 75%؟"}
    SOFT -- "نعم" --> MINI["Auto-Downgrade -> mini tier"]
    SOFT -- "لا" --> PRO["Use pro tier"]
    MINI & PRO --> REC["Execute & Accumulate Tokens/Cost/Latency"]
```

### عتبات الميزانية وأثرها التشغيلي

| العتبة | السلوك التلقائي | الهدف |
| :--- | :--- | :--- |
| **`< 75%`** | تشغيل بالفئة الأساسية (`pro`) | أعلى جودة للتخطيط الأولي المعقد |
| **`75% – 99%`** | تحويل تلقائي إلى `mini` | توفير حتى `8x` تكلفة و`3x` زمن لإكمال الصياغة |
| **`100%`** | إيقاف لطيف مع سبب واضح | منع الفواتير المنفلتة والانتظار اللانهائي |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فحص عدد الخطوات فقط (`max_steps`) وإهمال الرموز والتكلفة والزمن | قد تكفي 4 خطوات بمخرجات ضخمة لتجاوز الميزانية والمهلة الزمنية | توحيد الحدود الأربعة في دالة `can_continue()` قبل كل خطوة |
| إسقاط التشغيل باستثناء حاد عند بلوغ السقف دون حفظ ما أُنجز | يخسر المستخدم كل الجهد السابق | إرجاع مخرج منظم يوضح الخطوات المكتملة وسبب التوقف |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — تحسين تكلفة الوكلاء وتقليل زمن الاستجابة عبر اختيار النماذج والميزانيات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — إدارة القيود الإنتاجية للذكاء الاصطناعي التوليدي.

### ب) مصادر إضافية مختارة
- [FinOps Foundation — AI Cost Management](https://www.finops.org/) — مبادئ ضبط الإنفاق السحابي وتشغيل النماذج بكفاءة.
- [OpenAI Platform — Production Best Practices](https://platform.openai.com/docs/guides/production-best-practices) — إدارة زمن الاستجابة وحدود الرموز في الأنظمة الحية.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — *فهم عوامل زمن الاستجابة واستهلاك الرموز في الحلقات المتكررة.*
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *ضبط الميزانيات ومنع حلقات التكرار المكلفة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يختبر المثال سيناريوهين: الأول ينخفض فيه النموذج إلى `mini` عند عتبة `75%` وينهي الخمس خطوات بنجاح، والثاني يتوقف بلطف عند الحد الصلب.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/budget_controller.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة دالة تقرير تلخيصي للوفورات وإثبات التوفير مقابل التشغيل الكامل بفئة `Pro` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فرض حدود الخطوات والرموز والتكلفة والزمن قبل كل دورة.
- [ ] تخفيض فئة النموذج آلياً عند العتبة الناعمة ثم الإيقاف اللطيف عند السقف.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/budget_controller.py`](examples/budget_controller.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المتقدم**](../project-multi-agent-workflow-tracing-tests/README.md).

---

[⬅️ المحطة السابقة](../14-prompt-injection-and-tool-security/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-multi-agent-workflow-tracing-tests/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-reliable-production-orchestration/README.md)
