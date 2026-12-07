[⬅️ المحطة السابقة](../09-human-in-the-loop-approvals/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-mcp-enabled-agent-approval/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-multi-agent-coordination/README.md)

---

# المحطة 10 — `Agent test cases` | حالات اختبار الوكلاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/10-agent-test-cases/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — الموافقات البشرية داخل الحلقة](../09-human-in-the-loop-approvals/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_test_suite.py`](examples/agent_test_suite.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

اختبار الوكلاء يختلف عن اختبار الدوال التقليدية؛ فهنا لا نتحقق فقط من النص النهائي، بل يجب أن نتحقق من **مسار الأدوات المستدعاة (`Tool Trajectory`)**، وصحة معاملاتها، واحترام سقف الخطوات، وعدم استدعاء أي أداة محظورة.
بناء **مجموعة اختبار حتمية (`Deterministic Scenario Test Suite`)** يحوّل سلوك الوكيل إلى مواصفات قابلة للتحقق التلقائي قبل كل نشر.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم سيناريوهات اختبار (`AgentScenario`) تشمل المسار المتوقع، الأدوات المحظورة، وحد الخطوات.
2. التحقق من عقود معاملات الأدوات (مثل وجود `idempotency_key` في كل أداة كتابة).
3. كتابة اختبارات سلبية (`Negative Tests`) تثبت قدرة الحزمة على كشف المخالفات.
4. التحقق من حالات الرفض الآمن عند استقبال طلبات تدميرية.

---

## 3. الشرح المفاهيمي والتقني المركز

### أبعاد التحقق الأربعة في اختبار مسار الوكيل

```mermaid
flowchart LR
    SCN["AgentScenario"] --> RUN["Agent Under Test"]
    RUN --> C1["1. Status Check<br/>completed vs refused"]
    RUN --> C2["2. Tool Trajectory<br/>expected & forbidden tools"]
    RUN --> C3["3. Argument Contracts<br/>idempotency_key & schema"]
    RUN --> C4["4. Step Budget<br/>steps <= max_steps"]
```

### مقارنة مستويات التحقق في اختبارات الوكلاء

| مستوى الفحص | ماذا يثبت؟ | متى نحتاجه؟ |
| :--- | :--- | :--- |
| **`Final State / Status`** | هل اكتملت المهمة أو رُفضت بأمان؟ | في كل سيناريو أساسي وحدي |
| **`Tool Trajectory`** | هل استُدعيت الأدوات الصحيحة وبالترتيب السليم؟ | لمنع التخمين وتجاوز خطوات التحقق |
| **`Contract Invariants`** | هل احترم الوكيل قيود الأمان وعدم التكرار؟ | في جميع أدوات الكتابة والإنشاء |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء بمطابقة نص الإجابة النهائية (`String Equality`) | قد يجيب الوكيل بنص صحيح بعد استدعاء أداة خطيرة أو إهدار 10 خطوات | فحص `trajectory` والأدوات المحظورة وسقف الخطوات معاً |
| ترك اختبارات الوكلاء تعتمد على استدعاء API حي عشوائي في كل Commit | اختبارات بطيئة وهشة ومكلفة في CI | استخدام مزدوج: حزمة حتمية سريعة محلياً + عينة تقييم دورية حية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — أساسيات بناء حالات اختبار ومنهجيات تقييم الأنظمة الوكيلة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تحويل الأخطاء المكتشفة إلى اختبارات تراجع دائمة قبل الإطلاق.

### ب) مصادر إضافية مختارة
- [OpenAI Platform — Evaluation Best Practices](https://platform.openai.com/docs/guides/evals) — بناء حالات تقييم مهيكلة للنماذج وتدفقات الأدوات.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — التحقق من سلوك الأدوات والمخرجات في بيئات الاختبار.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — *كتابة حالات اختبار تتحقق من مسار الأدوات ومخرجات الوكيل.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *رصد أخطاء الاستنتاج واختبار سلوك الوكلاء المنهجي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق السكربت مشغّل اختبارات سيناريو حتمياً يتحقق من حالة الإنهاء، تسلسل الأدوات، الأدوات المحظورة، حد الخطوات، ووجود `idempotency_key` في أدوات الإنشاء.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/agent_test_suite.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تحقق ترتيب جزئي (Subset Ordered) وسيناريو حد الخطوات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من مسار الأدوات وعقود المعاملات بدلاً من النص النهائي فقط.
- [ ] كتابة اختبارات سلبية تضمن قدرة أداة الاختبار على كشف التراجعات.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/agent_test_suite.py`](examples/agent_test_suite.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المتوسط**](../project-mcp-enabled-agent-approval/README.md).

---

[⬅️ المحطة السابقة](../09-human-in-the-loop-approvals/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-mcp-enabled-agent-approval/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-multi-agent-coordination/README.md)
