[⬅️ المحطة السابقة](../04-state-and-context-management/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-single-agent-safe-tool/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-planning-and-orchestration/README.md)

---

# المحطة 05 — `Single-agent mini workflow` | سير عمل مصغر لوكيل واحد

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/05-single-agent-mini-workflow/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — إدارة الحالة والسياق](../04-state-and-context-management/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/single_agent_react.py`](examples/single_agent_react.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

نجمع الآن لبنات المستوى المبتدئ في **حلقة وكيل واحد متكاملة (`Single-Agent ReAct Loop`)**: يفكّر الوكيل (`Think`)، يختار أداة (`Act`)، يقرأ النتيجة (`Observe`)، ثم يكرر حتى يصل لإجابة نهائية.
لضمان أمان هذه الحلقة، نزودها بحارسين لا غنى عنهما: **سقف الخطوات (`max_steps`)** و**كاشف التكرار (`Loop Detector`)** الذي يوقف الوكيل فوراً إذا علِق في استدعاء الأداة نفسها بنفس المعاملات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء حلقة `Think -> Act -> Observe` واضحة وقابلة للتتبع خطوة بخطوة.
2. تسجيل مسار التنفيذ (`StepTrace`) لكل دورة مع المدخلات والملاحظات.
3. تطبيق كاشف حلقات التكرار عبر بصمة `(tool_name, canonical_arguments)`.
4. التوقف اللطيف عند الوصول إلى `max_steps` وإرجاع حالة صريحة (`AgentOutcome`).

---

## 3. الشرح المفاهيمي والتقني المركز

### تشريح حلقة ReAct الآمنة لوكيل واحد

```mermaid
flowchart TD
    G["هدف المستخدم (Goal)"] --> TH["Think: تحديد الخطوة التالية"]
    TH --> ACT{"أداة أم إجابة نهائية؟"}
    ACT -- "FINAL_ANSWER" --> DONE["إنهاء وإرجاع AgentOutcome(completed)"]
    ACT -- "Tool Call" --> LP{"هل تكررت بصمة الأداة أو انتهى max_steps؟"}
    LP -- "نعم" --> ABORT["توقف آمن: loop_stopped / max_steps_reached"]
    LP -- "لا" --> OBS["تنفيذ الأداة وتسجيل Observation"]
    OBS --> TH
```

### آليات الحماية في حلقة الوكيل المفرد

| آلية الحماية | ماذا تراقب؟ | الحالة الناتجة عند التفعيل |
| :--- | :--- | :--- |
| `max_steps` | الحد الأقصى لدورات التفكير والتنفيذ | `max_steps_reached` مع آخر أثر متاح |
| `Loop Detector` | تكرار نفس `(action, arguments)` أكثر من `max_repeats` | `loop_stopped` فوراً دون هدر خطوات إضافية |
| `StepTrace` | توثيق الفكرة والأداة والملاحظة في كل خطوة | مسار تدقيق واضح للتشخيص والاختبار |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| التعامل مع استدعاء أداة فاشل بإعادة إرسال الطلب نفسه بلا تغيير | دوران متكرر يستنزف الميزانية | فحص تكرار التوقيع وإجبار الوكيل على التوقف أو تغيير الاستراتيجية |
| دمج منطق الإجابة مع كود الأداة دون طبقة `StepTrace` | استحالة معرفة لماذا وصل الوكيل لنتيجة خاطئة | تخزين كل خطوة في قائمة `traces` وإرجاعها مع المخرج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — بناء دورة وكيل واحد كاملة مع أدوات محدودة وسقف خطوات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — مفاهيم التخطيط البسيط وتكرار الملاحظة حتى اكتمال المهمة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — تصميم حلقة الوكيل البسيط ومعايير التوقف الآمن.
- [OpenAI Platform — Function Calling Guide](https://platform.openai.com/docs/guides/function-calling) — تحديث سجل الرسائل بملاحظات الأدوات بين الدورات.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — LangChain Crash Course for Beginners](https://www.youtube.com/watch?v=lG7Uxts9SXs) *(EN)* — *بناء وكيل فردي ينفذ دورة التفكير والفعل والملاحظة.*
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *تطبيق عملي لتدفق وكيل واحد بحلقة تحكم واضحة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال وكيلاً مصغراً يحقق في حالة طلب واسترداد عبر خطوتين، ثم يختبر سيناريو عطل متكرر (`force_stuck=True`) لإثبات تدخل كاشف الحلقات فوراً.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/single_agent_react.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة أداة ثالثة والتحقق من حد الخطوات في حالة طلب مركب (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تنفيذ حلقة `Think -> Act -> Observe` كاملة بوضوح.
- [ ] حماية الحلقة بسقف الخطوات (`max_steps`) وكاشف التكرار.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/single_agent_react.py`](examples/single_agent_react.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المبتدئ**](../project-single-agent-safe-tool/README.md).

---

[⬅️ المحطة السابقة](../04-state-and-context-management/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-single-agent-safe-tool/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-planning-and-orchestration/README.md)
