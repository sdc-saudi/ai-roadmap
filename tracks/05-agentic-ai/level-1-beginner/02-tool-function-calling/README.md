[⬅️ المحطة السابقة](../01-agent-vs-workflow/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-apis-and-json-schemas/README.md)

---

# المحطة 02 — `Tool/function calling` | استدعاء الأدوات والدوال (Tool Calling)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/02-tool-function-calling/notebook.ipynb)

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
- [OpenAI Platform — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — الدليل الرسمي لتصميم تعريفات الأدوات وحلقة الاستدعاء.
- [Claude Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — التوثيق الرسمي لتصميم عقود استدعاء الأدوات والوظائف بأمان.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إرشادات تصميم واجهات الأدوات بوضوح وتقليل التباس النموذج.



### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *طلبات HTTP وتصميم REST APIs وJSON.*
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — *بناء خوادم بروتوكول MCP وربط الأدوات بلغة Python.*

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
