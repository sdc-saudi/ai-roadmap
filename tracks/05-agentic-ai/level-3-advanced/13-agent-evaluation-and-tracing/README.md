[⬅️ المحطة السابقة](../12-long-running-agents-and-recovery/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-prompt-injection-and-tool-security/README.md)

---

# المحطة 13 — `Agent evaluation and tracing` | تقييم وتتبع مسارات الوكلاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/13-agent-evaluation-and-tracing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — الوكلاء طويلو التشغيل والتعافي](../12-long-running-agents-and-recovery/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما ينجح وكيلان في الوصول للإجابة الصحيحة، لكن أحدهما استغرق خطوتين بتكلفة 800 رمز والآخر استدعى أداة خاطئة وتسبب في 3 خطوات إضافية، فإنهما ليسا متساويين أبداً!
يتيح **التتبع الهيكلي (`Span Tracing`)** ربط كل استدعاء نموذج أو أداة بمعرّف تتبع أب (`trace_id` و`parent_span_id`)، بينما تقيس مؤشرات المسار (**`Tool Precision / Recall` و`Step Efficiency`**) جودة الأداء الفعلي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مسجل مقاطع شجري (`Span Tracer`) يربط `span_id` بالمعرّف الأب `parent_span_id` ومعرف التتبع `trace_id`.
2. حساب دقة اختيار الأدوات (`tool_precision` و`tool_recall`) مقارنة بالأدوات المتوقعة.
3. قياس كفاءة الخطوات (`step_efficiency = optimal_steps / actual_llm_steps`) واستهلاك الرموز والزمن.
4. مقارنة مسار مثالي بمسار صاخب لإبراز التراجع غير المرئي عند النظر للنتيجة النهائية فقط.

---

## 3. الشرح المفاهيمي والتقني المركز

### شجرة المقاطع (Span Tree) وحساب مقاييس التقييم

```mermaid
flowchart TD
    R["Root Span: agent.run (tr-101 / sp-001)"] --> L1["llm.plan_1 (sp-002 · 420 tok)"]
    R --> T1["tool: search_kb (sp-003 · 45ms)"]
    R --> L2["llm.plan_2 (sp-004 · 380 tok)"]
    R --> T2["tool: create_ticket (sp-005 · 60ms)"]
    L1 & T1 & L2 & T2 --> EVAL["Evaluator<br/>Precision · Recall · Efficiency"]
```

### مقاييس تقييم مسار الوكيل

| المقياس | معادلة الحساب | ما المشكلة التي يكشفها؟ |
| :--- | :--- | :--- |
| **`Tool Precision`** | الأدوات الصحيحة ÷ إجمالي استدعاءات الأدوات | استدعاء أدوات زائدة أو غير ذات صلة |
| **`Tool Recall`** | الأدوات الصحيحة ÷ الأدوات المتوقعة | تجاهل خطوة فحص أو تحقق إلزامية |
| **`Step Efficiency`** | الخطوات المثالية ÷ خطوات النموذج الفعلية | التفاف الوكيل ودورانه الزائد قبل الإجابة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تسجيل السجلات كنصوص مسطحة بدون `trace_id` و`parent_span_id` | تختلط طلبات المستخدمين المتزامنين ويستحيل رسم مسار التنفيذ | تمرير `trace_id` و`parent_span_id` عبر جميع طبقات الوكيل |
| تقييم نجاح المهمة النهائية فقط دون قياس كفاءة المسار | يتسلل بطء وتضخم تكلفة صامت إلى الإنتاج | دمج `tool_precision` و`step_efficiency` داخل بوابة الاختبار |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — منهجية تقييم جودة قرارات الوكلاء وتتبع مسارات التنفيذ خطوة بخطوة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — استخدام البيانات الموثقة لتحليل الأعطال وتحسين الأوامر والأدوات.

### ب) مصادر إضافية مختارة
- [OpenTelemetry — Traces Concept](https://opentelemetry.io/docs/concepts/signals/traces/) — المعيار المفتوح لهيكلة `trace_id`، `span_id`، و`parent_span_id`.
- [OpenAI Platform — Evaluation Best Practices](https://platform.openai.com/docs/guides/evals) — بناء مقاييس تقييم آلية لتدفقات النماذج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تتبع الخطوات الداخلية وحساب مقاييس دقة الوكيل.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *قياس موثوقية الوكلاء واكتشاف انحراف مسارات الأدوات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن السكربت مسارين للوكيل عبر شجرة مقاطع كاملة (`Span`) ويحسب آلياً `tool_precision` و`tool_recall` و`step_efficiency` و`total_tokens`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/agent_tracer_evaluator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة كشف الشجرة المكسورة (Orphan Spans) وحساب زمن المسار الحرج (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تسجيل مسار الوكيل بهيكلة `trace_id` و`parent_span_id`.
- [ ] حساب `tool_precision`، `tool_recall`، و`step_efficiency`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-long-running-agents-and-recovery/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-prompt-injection-and-tool-security/README.md)
