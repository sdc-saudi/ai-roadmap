[⬅️ المحطة السابقة](../../level-3-advanced/15-cost-and-latency-budgets/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-permissions-and-sandboxing/README.md)

---

# المحطة 16 — `Reliable production orchestration` | التنسيق الإنتاجي الموثوق

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/16-reliable-production-orchestration/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 15 — ميزانيات التكلفة وزمن الاستجابة](../../level-3-advanced/15-cost-and-latency-budgets/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في بيئة الإنتاج الحقيقية، تتعثر الشبكات وترتفع أخطاء `503` المؤقتة من مزوّدي النماذج أو قواعد البيانات.
إذا أعاد الوكيل المحاولة بلا ضوابط فقد يضاعف الأعطال (`Retry Storm`) أو ينشئ عمليات مكررة! يجمع **المنسق الإنتاجي الموثوق** بين **قاطع الدائرة (`Circuit Breaker`)** و**إعادة المحاولة الأسية مع التشتيت (`Exponential Backoff + Jitter`)** و**ذاكرة عدم التكرار (`Idempotency Cache`)** مع تشغيل آمن لمكتبة `asyncio`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء قاطع دائرة بآلة حالات مكتملة (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`).
2. تطبيق إعادة المحاولة الأسية مع عشوائية منضبطة (`Jitter`) لتفادي تزامن المحاولات.
3. حماية استدعاءات الأدوات عبر `Idempotency Cache` يمنع إعادة تنفيذ العمليات الناجحة.
4. استخدام دالة `run_coro()` الآمنة لتفادي خطأ `asyncio.run()` داخل بيئات مثل Jupyter/Colab.

---

## 3. الشرح المفاهيمي والتقني المركز

### آلة حالات قاطع الدائرة مع إعادة المحاولة وعدم التكرار

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: failures >= threshold
    OPEN --> HALF_OPEN: cooldown_ticks reached
    HALF_OPEN --> CLOSED: probe succeeds
    HALF_OPEN --> OPEN: probe fails
```

### أعمدة الاعتمادية الثلاثة في تنسيق الوكلاء

| الآلية | ما المشكلة التي تحلها؟ | متى تعمل؟ |
| :--- | :--- | :--- |
| **`Idempotency Cache`** | تكرار إنشاء تذاكر أو خصم مبالغ عند إعادة الطلب | قبل أي محاولة تنفيذ لنفس `idempotency_key` |
| **`Retry + Jitter`** | النجاة من أخطاء الشبكة العابرة دون إغراق الخادم | عند الأخطاء المؤقتة بينما الدائرة مغلقة |
| **`Circuit Breaker`** | حماية النظام من الانتظار الطويل أمام مزوّد معطّل | بعد بلوغ حد الإخفاقات المتتالية |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استدعاء `asyncio.run()` مباشرة داخل دفاتر Colab أو Jupyter | يرفع `RuntimeError: asyncio.run() cannot be called from a running event loop` | استخدام مغلف `run_coro()` الذي يفحص `asyncio.get_running_loop()` |
| إعادة المحاولة بنفس الزمن الثابت دون `Jitter` | يتزامن مئات الوكلاء في الضرب على الخدمة اللحظة نفسها (`Thundering Herd`) | إضافة تشتيت عشوائي مضبوط بين المحاولات |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — نقل أنظمة الوكلاء من النماذج الأولية إلى خدمات إنتاجية موثوقة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — أنماط التحمل وإدارة الأخطاء العابرة في الأنظمة التوليدية.

### ب) مصادر إضافية مختارة
- [Martin Fowler — CircuitBreaker Pattern](https://martinfowler.com/bliki/CircuitBreaker.html) — الشرح المرجعي الكلاسيكي لآلية قاطع الدائرة وحالاته الثلاث.
- [AWS Builders' Library — Timeouts, Retries and Backoff with Jitter](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) — أفضل الممارسات لمنع عواصف إعادة المحاولة وحماية الخدمات.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *تحويل تنسيق الوكلاء إلى بنية إنتاجية موثوقة.*
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *إدارة التوازي وقواطع الدوائر في الأنظمة الموزعة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق السكربت منسّقاً غير متزامن عبر `run_coro()` يتعافى من عطل عابر، يعيد استخدام النتيجة من الكاش، ويفتح قاطع الدائرة ثم يعيده للعمل عبر `HALF_OPEN`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/reliable_orchestrator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة عدادات القياس والتحقق من عدم تسرب الإخفاق لطبقة التكرار بعد OPEN (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم حالات `CLOSED` و`OPEN` و`HALF_OPEN` في قاطع الدائرة.
- [ ] الجمع بين الكاش وإعادة المحاولة بالتشتيت (`Jitter`) وحماية `run_coro()`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-cost-and-latency-budgets/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-permissions-and-sandboxing/README.md)
