[⬅️ المحطة السابقة](../01-agent-vs-workflow/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-apis-and-json-schemas/README.md)

---

# المحطة 02 — `Tool/function calling` | استدعاء الأدوات والدوال (Tool Calling)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/02-tool-function-calling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — الفرق بين الوكيل وسير العمل الثابت](../01-agent-vs-workflow/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

النموذج اللغوي لا ينفّذ الدوال بنفسه؛ بل يُخرج طلباً مهيكلاً بصيغة `JSON` يحتوي اسم الأداة ومعاملاتها، ويتولى تطبيقك فحص الطلب وتنفيذه وإرجاع النتيجة للنموذج.
بناء **سجل أدوات موصّف (`Typed Tool Registry`)** وموزّع صارم (`Dispatcher`) يحمي النظام من أخطاء الأنواع والمعاملات المفقودة واستدعاء دوال غير مصرّح بها.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تعريف مواصفات الأدوات (`ToolSpec` و`ParamSpec`) بأنواع صريحة ووصف واضح.
2. بناء `ToolRegistry` يسجّل الأدوات ويصدّر وصفها الموحد للنموذج.
3. التحقق الصارم من معاملات `JSON` قبل التنفيذ (بما فيها رفض قبول `bool` بصفته `int` في Python).
4. إرجاع كائن `ToolResult` موحد يحمل حالة النجاح أو رسالة خطأ قابلة للإصلاح.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة استدعاء الأدوات بين النموذج والتطبيق

```mermaid
flowchart LR
    M["LLM / Planner"] -- "JSON Tool Call" --> D["ToolDispatcher"]
    D --> V{"فحص الاسم والأنواع"}
    V -- "صالح" --> FN["تنفيذ الدالة المحلية"]
    V -- "خطأ" --> ERR["ToolResult(ok=False, error)"]
    FN --> OK["ToolResult(ok=True, output)"]
    OK --> M
    ERR --> M
```

### أوضاع الفشل الشائعة في Tool Calling وكيفية التعامل معها

| نوع الخلل | المسبب الشائع | استجابة الموزّع الآمن |
| :--- | :--- | :--- |
| `Malformed JSON` | انقطاع مخرج النموذج أو علامات زائدة | إرجاع `ToolResult` بخطأ واضح دون إسقاط البرنامج |
| `Unknown Tool` | هلوسة اسم أداة غير موجودة بالسجل | رفض فوري مع قائمة أو وصف دقيق للأدوات المسجلة |
| `Type / Missing Arg` | تمرير `bool` أو نص بدل `int` | فحص الأنواع صراحة وإعادة الخطأ للنموذج ليصحح |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام `eval()` أو تنفيذ أسماء دوال ديناميكية من مخرج النموذج مباشرة | ثغرة تنفيذ أوامر خطيرة (`RCE`) أو استدعاء دوال داخلية | حصر التنفيذ في قاموس أسماء صريح داخل `ToolRegistry` |
| إهمال التحقق من `isinstance(True, int)` في Python | في Python القيمة `True` تُعد `int` وقد تمرر قيم منطقية خطأً كأرقام | فحص `isinstance(val, bool)` ورفضه صراحة قبل قبول `int`/`float` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — شرح نمط Tool Use وإعطاء النماذج قدرة التفاعل مع العالم الخارجي.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — أساسيات ربط النماذج بالدوال البرمجية واستهلاك مخرجاتها.

### ب) مصادر إضافية مختارة
- [OpenAI Platform — Function Calling Guide](https://platform.openai.com/docs/guides/function-calling) — الدليل الرسمي لتصميم تعريفات الأدوات وحلقة الاستدعاء.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إرشادات تصميم واجهات الأدوات بوضوح وتقليل التباس النموذج.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What is MCP? Integrate Agents with APIs](https://www.youtube.com/watch?v=eur8dUO9mvE) *(EN)* — *كيف يستدعي الوكيل الأدوات والواجهات الخارجية بدقة.*
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *ربط الدوال البرمجية بالنموذج اللغوي لتنفيذ مهام حقيقية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق السكربت سجل أدوات متكاملاً يضم أداتي حساب تعويض SLA والبحث عن مالك الخدمة، ويختبر استدعاءات سليمة وأخرى تالفة أو غير مصرح بها.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/tool_calling_dispatcher.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة أداة جديدة مع فحص صارم للمعاملات والنطاقات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فصل تعريف الأداة (`ToolSpec`) عن منطق الفحص والتنفيذ (`ToolRegistry`).
- [ ] التحقق الصارم من الأنواع والمدخلات قبل تشغيل أي دالة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-agent-vs-workflow/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-apis-and-json-schemas/README.md)
