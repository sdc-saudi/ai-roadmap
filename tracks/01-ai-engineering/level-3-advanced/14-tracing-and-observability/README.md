[⬅️ المحطة السابقة](../13-prompt-injection-and-access-control/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-multimodal-rag-eval-suite/README.md)

---

# المحطة 14 — `Tracing and observability` | التتبع والمراقبة اللحظية للأنظمة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/14-tracing-and-observability/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — حقن الأوامر والتحكم بالوصول](../13-prompt-injection-and-access-control/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ai_tracer.py`](examples/ai_tracer.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يشتكي مستخدم من بطء الإجابة أو رد خاطئ في نظام RAG متعدد الخطوات، لا تكفي رسائل `print()`!  
تمنح **قابلية المراقبة والتتبع (`Tracing & Observability`)** مهندس الذكاء الاصطناعي رؤية كاملة على مستوى كل طلب (`Trace ID`) وكل مرحلة فرعية (`Span`: `retrieve`، و`rerank`، و`llm_generate`، و`validate`) لمعرفة أين ضاع الوقت (`p95 Latency`)، وكم استهلكت كل مرحلة من الرموز، مع تنقيح البيانات الشخصية (`PII Redaction`) تلقائياً قبل كتابة السجلات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم بنية **Trace** و**Spans** المستوحاة من معيار **OpenTelemetry**.
2. قياس زمن كل مرحلة فرعية باستخدام `Context Manager` (`with tracer.span(...)`) وتخزينها بصيغة `JSONL` مهيكلة.
3. حساب مؤشرات **`p50` و`p95`** لكل خطوة لتحديد عنق الزجاجة الحقيقي في النظام (`Bottleneck Analysis`).
4. تطبيق تنقيح البيانات الشخصية (`PII`) والمفاتيح تلقائياً على سمات التتبع (`Span Attributes`) قبل حفظ السجلات.

---

## 3. الشرح المفاهيمي والتقني المركز

### تشريح شجرة التتبع (Distributed AI Trace)

```mermaid
flowchart TD
    T["Trace ID: tr-9042 (Total: 420 ms)"] --> S1["Span 1: guard_input (2 ms)"]
    T --> S2["Span 2: hybrid_retrieve (68 ms)"]
    T --> S3["Span 3: llm_generate (340 ms · 81% of latency!)"]
    T --> S4["Span 4: validate_citations (10 ms)"]
```

### لماذا نراقب `p95` وليس المتوسط (`Average`) فقط؟
- المتوسط قد يخفي معاناة `10%` من المستخدمين! مثلاً إذا كان `9` طلبات تستغرق `100ms` وطلب واحد يستغرق `2500ms`، يبدو المتوسط `340ms` مقبولاً، بينما **`p95`** يكشف التأخر الشديد الحقيقي فوراً.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تسجيل `raw_prompt` بالكامل في السجلات | تسريب أرقام الهوية والجوالات والمفاتيح في ملفات المراقبة | تمرير سمات المقطع (`Span`) عبر `redact_pii()` تلقائياً قبل الحفظ |
| جمع أزمنة جميع الخطوات في رقم واحد دون تفصيل | استحالة معرفة هل البطء من مخزن المتجهات أم من النموذج اللغوي (`LLM`) | تتبع كل خطوة بوصفها مقطع تتبع (`Span`) مستقل بالزمن والحالة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Evaluating and Debugging Generative AI](https://www.deeplearning.ai/courses/evaluating-debugging-generative-ai) — تتبع الخطوات وتشخيص أخطاء سلاسل التوليد.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — مراقبة التطبيقات وضبط جودتها.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تسجيل المخرجات ومراجعة الأعطال.

### ب) مصادر إضافية مختارة
- [OpenTelemetry — Traces & Spans Concepts](https://opentelemetry.io/docs/concepts/signals/traces/) — المعيار المفتوح لتتبع الأنظمة الموزعة.
- [OpenLLMetry (Traceloop)](https://github.com/traceloop/openllmetry) — تطبيق OpenTelemetry القياسي لأنظمة الذكاء الاصطناعي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تتبع سلسلة الاستدعاءات ومراقبة الأداء والكمون.*
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *مراقبة جودة المخرجات ورصد الأعطال في الأنظمة الحية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال متتبّعاً (`AITracer`) يعتمد على `contextmanager` لقياس أزمنة `retrieve` و`rerank` و`llm_generate` مع تنقيح تلقائي للبيانات الشخصية (`PII`) وتصدير سجل `JSONL` وحساب `p50` و`p95` لتحديد المرحلة الأبطأ آلياً.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/ai_tracer.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تنقيح أرقام الجوال في `sanitize_attrs()` وتسجيل خطأ `validate_json` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين `Trace ID` و`Span ID` وسبب مراقبة `p95` بدلاً من المتوسط وحده.
- [ ] تنقيح البيانات الشخصية والأسرار داخل سمات التتبع تلقائياً قبل الكتابة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ai_tracer.py`](examples/ai_tracer.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-prompt-injection-and-access-control/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-multimodal-rag-eval-suite/README.md)
