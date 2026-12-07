[⬅️ مشروع المستوى المبتدئ](../../level-1-beginner/project-ai-assistant-structured-output/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../06-embeddings-and-semantic-search/README.md)

---

# المحطة 05 — `FastAPI & async services` | خدمات FastAPI والبرمجة غير المتزامنة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/05-fastapi-and-async-services/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المبتدئ — المحطات `01`–`04`](../../level-1-beginner/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/async_ai_service.py`](examples/async_ai_service.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تطبيقات الذكاء الاصطناعي تعتمد على عمليات انتظار شبكة طويلة (`I/O-Bound`): استدعاء نموذج لغوي يستغرق ثانية، والبحث في مخزن متجهات يستغرق 100 ميلي ثانية.  
إذا نُفّذت هذه الاستدعاءات بشكل متسلسل متزامن (`Synchronous / Blocking`) فسيغلق الخادم أبوابه أمام بقية المستخدمين! تمنح **FastAPI** مع **`asyncio`** قدرة فائقة على معالجة عشرات الطلبات المتزامنة معاً مع تحديد السقف الآمن عبر **`asyncio.Semaphore`** وتوثيق العقود البرمجية باستخدام **Pydantic**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين المهام المقيدة بالشبكة (`I/O-bound`) والمهام المقيدة بالمعالج (`CPU-bound`) واختيار `async def` مقابل `def` في FastAPI.
2. تسريع استدعاءات الدفعات (`Batch AI Requests`) عبر `asyncio.gather` مع ضبط التوازي عبر `asyncio.Semaphore`.
3. تصميم عقود طلبات واستجابات FastAPI واضحة تتحقق من المدخلات وتفرض مهلاً زمنية (`asyncio.wait_for`).
4. تجنّب الكود الحاجب (`time.sleep`، و`requests.get`) داخل حلقات الأحداث غير المتزامنة (`Event Loop`).

---

## 3. الشرح المفاهيمي والتقني المركز

### مقارنة التنفيذ المتسلسل مقابل غير المتزامن المحكوم عبر `Semaphore`

```mermaid
flowchart LR
    BATCH["5 طلبات لنموذج (كل طلب 0.2s)"] --> SEQ["Synchronous<br/>5 × 0.2s = 1.0s"]
    BATCH --> ASYNC["Async + Semaphore(3)<br/>~0.4s (تحكم كامل بدون إغراق المزوّد)"]
```

### متى نستخدم `async def` مقابل `def` في FastAPI؟

| نوع المسار (`Endpoint`) | الكلمة المفتاحية | مثال عملي |
| :--- | :--- | :--- |
| استدعاء `httpx.AsyncClient` أو DB غير متزامنة | `async def` | مسار `/v1/chat` الذي ينتظر API النموذج |
| عمليات CPU ثقيلة أو مكتبات متزامنة قديمة | `def` (يعمل في ThreadPool) | استدعاء مكتبة OCR أو تقطيع CPU خالص |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الخطير في الخدمة | الحل الصحيح |
| :--- | :--- | :--- |
| استخدام `time.sleep()` أو `requests.post()` داخل `async def` | يجمّد حلقة الأحداث (`Event Loop`) بالكامل ويعطل جميع المستخدمين! | استخدام `await asyncio.sleep()` و`httpx.AsyncClient` |
| إطلاق `asyncio.gather()` على 500 طلب دفعة واحدة بدون سقف | يتلقى النظام حظر `429 Rate Limit` فورياً | تقييد التزامن عبر `async with asyncio.Semaphore(max_concurrency)` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تنظيم استدعاءات النماذج المتعددة ضمن خدمات متسلسلة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — بناء واجهات التطبيقات الخلفية للذكاء الاصطناعي.

### ب) مصادر إضافية مختارة
- [FastAPI Official Documentation — Concurrency and async / await](https://fastapi.tiangolo.com/async/) — المرجع الأدق لفهم `async def` مقابل `def` في FastAPI.
- [Python `asyncio` Official Documentation](https://docs.python.org/3/library/asyncio-task.html) — مرجع `gather` و`Semaphore` و`wait_for`.


### ج) شروحات فيديو مختارة (YouTube)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *بناء خدمات ويب غير متزامنة والتحقق من المخططات عبر FastAPI.*
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *مبادئ خدمات REST والأداء الخلفي للواجهات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقيس المثال عملياً الفرق بين معالجة دفعة من `6` استعلامات بالطريقة المتسلسلة مقابل التنفيذ غير المتزامن المضبوط عبر `asyncio.Semaphore` ومهلة `asyncio.wait_for` مع نموذج محاكاة عقد خدمة FastAPI.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/async_ai_service.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة حدود التوازي وعزل الأخطاء عبر `return_exceptions=True` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم أثر `blocking I/O` على Event Loop وكيفية استبداله بالكلمة المفتاحية `await`.
- [ ] استخدام `asyncio.Semaphore` لمنع إغراق مزوّد الواجهة البرمجية (`API`) بالطلبات المتزامنة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/async_ai_service.py`](examples/async_ai_service.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ مشروع المستوى المبتدئ](../../level-1-beginner/project-ai-assistant-structured-output/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../06-embeddings-and-semantic-search/README.md)
