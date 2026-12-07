[⬅️ المحطة السابقة](../03-prompt-design-and-structured-output/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-ai-assistant-structured-output/README.md)

---

# المحطة 04 — `AI UX and error handling` | تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/04-ai-ux-and-error-handling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — هندسة الأوامر والمخرجات المهيكلة](../03-prompt-design-and-structured-output/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/resilient_ai_ux.py`](examples/resilient_ai_ux.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

استدعاءات النماذج اللغوية أبطأ بكثير من استعلامات قواعد البيانات التقليدية، كما أنها عرضة لانقطاع المزوّد أو قيود المعدل (`429 Rate Limit`).  
تعتمد تجربة المستخدم الجيدة (`AI UX`) على مبدأين متلازمين: **التدفق التدريجي (`Streaming`)** لتقليل زمن ظهور أول حرف (`TTFT — Time To First Token`)، و**المتانة (`Resilience`)** عبر التبديل التلقائي لنموذج بديل (`Fallback`) أو فتح قاطع الدائرة (`Circuit Breaker`) وعرض رسالة خطأ واضحة ومفيدة بدلاً من تجميد الشاشة أو كشف `Stack Trace` خام!

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. قياس زمن أول رمز (`TTFT`) مقابل الزمن الإجمالي للاستجابة عند تفعيل `Streaming`.
2. تطبيق سلسلة **المزوّد الاحتياطي (`Provider Fallback Chain`)** للانتقال السلس لنموذج ثانوي عند تعطل الأساسي.
3. بناء آلية **قاطع الدائرة (`Circuit Breaker`)** لمنع استنزاف الطلبات نحو مزوّد متعطل مؤقتاً.
4. تحويل الاستثناءات التقنية (`429`، و`503`، و`Timeout`) إلى رسائل مستخدم آمنة وواضحة بدون تسريب أسرار.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار حماية تجربة المستخدم عند الأعطال

```mermaid
flowchart TD
    REQ["User Request"] --> CB{"Circuit Breaker<br/>Open?"}
    CB -- "Yes" --> FB["Fallback Model / Cached Reply"]
    CB -- "No" --> P1["Primary Streaming Model"]
    P1 -- "OK" --> UX["Stream Chunks + Measure TTFT"]
    P1 -- "429 / 503 / Timeout" --> ERR["Record Failure + Try Fallback"]
    ERR --> FB
```

### حالات قاطع الدائرة (`Circuit Breaker States`)

| الحالة | السلوك | متى تنتقل؟ |
| :--- | :--- | :--- |
| `CLOSED` | تمرر الطلبات للمزوّد الأساسي طبيعياً | عند تكرار الإخفاق `N` مرات تنتقل إلى `OPEN` |
| `OPEN` | تحوّل الطلبات فوراً للاحتياطي دون إضاعة وقت الانتظار | بعد انتهاء مهلة التهدئة (`cooldown_s`) تنتقل إلى `HALF_OPEN` |
| `HALF_OPEN` | تسمح بطلب اختباري واحد للتأكد من تعافي المزوّد | إن نجح تعود إلى `CLOSED`، وإن فشل تعود إلى `OPEN` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره على المستخدم والأمان | الحل الصحيح |
| :--- | :--- | :--- |
| انتظار اكتمال النص كاملاً قبل عرضه لطلبات طويلة | يشعر المستخدم أن التطبيق متجمد لثوانٍ | بث المخرجات عبر `Streaming` وقياس `TTFT` |
| طباعة رسالة الخطأ الخام من SDK في واجهة المستخدم | يربك المستخدم وقد يكشف مفاتيح أو مسارات خادم داخلية | ترجمة الأكواد عبر طبقة `map_error_to_user_message()` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — دروس بناء تطبيقات AI موجهة للمستخدم ومعالجة حالات التعثر.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — وحدات التحقق المتسلسل وتصميم أنظمة مساعدة موثوقة.

### ب) مصادر إضافية مختارة
- [OpenAI — Streaming Responses & Error Codes](https://platform.openai.com/docs/api-reference/streaming) — المرجع العملي للتعامل مع تدفق الأحداث وأكواد الأخطاء.
- [Martin Fowler — Circuit Breaker Pattern](https://martinfowler.com/bliki/CircuitBreaker.html) — الشرح الهندسي الكلاسيكي لنمط قاطع الدائرة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *تطوير تطبيقات تفاعلية بالاعتماد على النماذج اللغوية ومعالجة أخطائها.*
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *تصميم استجابات واضحة ومعالجة حالات الفشل في الواجهات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محاكاة كاملة لمولد تدفق (`Streaming Generator`) يحسب `TTFT`، وسلسلة fallback من مزوّد رئيسي يتعطل مؤقتاً إلى مزوّد احتياطي، مع قاطع دائرة ورسائل خطأ آمنة باللغة العربية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/resilient_ai_ux.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب زمن أول رمز `TTFT` وإضافة رسالة خطأ `401` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم الفرق بين `TTFT` وزمن الاستجابة الكلي وأثرهما على تجربة المستخدم.
- [ ] بناء نمط Fallback + Circuit Breaker + رسائل خطأ آمنة بدون كشف تفاصيل داخلية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/resilient_ai_ux.py`](examples/resilient_ai_ux.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-prompt-design-and-structured-output/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-ai-assistant-structured-output/README.md)
