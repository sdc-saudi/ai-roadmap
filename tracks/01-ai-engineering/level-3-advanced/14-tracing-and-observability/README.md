[المحطة السابقة: حقن الأوامر والتحكم بالوصول](../13-prompt-injection-and-access-control/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: خدمة RAG متعددة الوسائط](../project-multimodal-rag-eval-suite/README.md)

# التتبع والمراقبة اللحظية للأنظمة (`Tracing & Observability`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/14-tracing-and-observability/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` معيار OpenTelemetry GenAI وإحصاءات الذيل + `45 د` بناء وتجربة في Colab + `30 د` معالج التنقيح قبل التصدير وتحليل نقطة الاختناق + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | حقن الأوامر والتحكم بالوصول (`13`) |
| **الحزم الفعلية** | `opentelemetry-sdk`، `pydantic`، `numpy`، `httpx`، `respx`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ai_tracer.py`](examples/ai_tracer.py) · [`examples/fixtures/recorded_telemetry_cassette.json`](examples/fixtures/recorded_telemetry_cassette.json) · [`examples/fixtures/telemetry_traces_sample.json`](examples/fixtures/telemetry_traces_sample.json) · [`assignment.md`](assignment.md) · [`tests/test_observability_checkpoint.py`](tests/test_observability_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما يبطؤ نظام RAG متعدد المراحل أو تتضخم فاتورة الاستدلال أو يتكرر فشل التحقق من الاستشهادات في الإنتاج، تفشل رسائل `print()` والقوائم المسطّحة تماماً في كشف السبب الجذري؛ لأنها تفقد العلاقة الشجرية بين الطلب الأب (`Root Span`) والمراحل الفرعية (`Child Spans`) وتُخفي قفزات كمون الذيل (`p95` / `p99`). والأسوأ من ذلك أن تسجيل سمات الطلب الخام دون تنقيح مسبق يحوّل منصة المراقبة إلى مستودع مسرّب للبيانات الشخصية ومفاتيح API في انتهاك صريح لنظام حماية البيانات الشخصية (`PDPL`).

تبني هذه المحطة منظومة تتبع ومراقبة قياسية مبنية على **`opentelemetry-sdk`** الحقيقي عبر أربع ركائز إنتاجية:
1. **شجرة نطاقات تتبع متداخلة حقيقية (`TracerProvider` Parent-Child Trees):** يفتح كل طلب نطاقاً جذرياً `rag.request` (بمعرّف `trace_id` من `32` خانة سداسية ومعرّف `span_id` من `16` خانة) يتفرع منه أربعة نطاقات فرعية مرتبطة عبر `parent_span_id`: `rag.retrieve` و`rag.rerank` و`gen_ai.chat` و`rag.verify`.
2. **اصطلاحات OpenTelemetry القياسية للذكاء التوليدي (`GenAI Semantic Conventions`):** توثيق موحّد للسمات `gen_ai.system` و`gen_ai.operation.name` و`gen_ai.request.model` و`gen_ai.usage.input_tokens` و`gen_ai.usage.output_tokens` و`gen_ai.response.finish_reasons` وتكلفة الاستدلال `gen_ai.cost_usd`.
3. **معالج تنقيح مسبق قبل التصدير (`PIISecretRedactingSpanProcessor`):** يعترض كل نطاق تتبع (`Span`) قبل وصوله إلى أي مصدّر (`InMemorySpanExporter` أو `JsonlGenAISpanExporter`) لينقّح المفاتيح الشرطية الحقيقية (`sk-...`، `sk-proj-...`، `sk-ant-...`، `ghp_...`، `hf_...`، `Bearer ...`) والبيانات السعودية الحساسة (الجوال `+966`/`05`، رقم الهوية الوطنية والإقامة، `IBAN SA...`، البريد الإلكتروني).
4. **مخطط تصدير `JSONL` وتحليل `p50`/`p95`/`p99` الدقيق (`numpy.percentile`):** يُصدر كل نطاق وفق مخطط `otel_genai_jsonl_v1` الجاهز للاستهلاك لاحقاً في محطة الحوكمة والمراقبة الإنتاجية (`19`)، ويحسب نسب مساهمة كل مرحلة في الكمون لتحديد **المرحلة الأبطأ (`Bottleneck`)** بدقة إحصائية.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **طبقة التتبع (`SDK`)** | **`OpenTelemetry SDK` + `GenAI Semantic Conventions`** | **`OpenLLMetry` (`Traceloop`)** لتغطية سريعة تلقائية لمكتبات `OpenAI` و`Anthropic` فوق `OTel` نفسه | كتابة متتبع مخصص بقوائم `Python` مسطّحة أو رسائل `print()` بلا `trace_id` و`parent_span_id` |
| **التنقيح وحماية `PDPL`** | **`SpanProcessor` مخصص للتنقيح قبل التصدير** داخل التطبيق + سياسة فلترة إضافية في `OTel Collector` | تمرير `hash(user_id)` فقط وحجب `prompt_preview` كلياً في البيئات المالية والصحية شديدة التنظيم | الاعتماد على تعبير نمطي ناقص مثل `sk_` بالشرطة السفلية فقط مما يسرّب مفاتيح `sk-proj-` الحقيقية |
| **منصة التخزين والعرض** | **`Langfuse` (مفتوح المصدر / استضافة ذاتية)** أو **`Grafana Tempo + OTLP`** فوق معيار `OpenTelemetry` | **`Phoenix (Arize)`** إذا كان تركيز الفريق الأساسي على تتبع وتقييم خطوط `RAG` محلياً | ربط شيفرة التطبيق بواجهة تتبع مغلقة مملوكة لمزوّد واحد يصعب استبدالها لاحقاً |
| **قياس الكمون والتكلفة** | تتبع **`p50` و`p95` و`p99`** لكل نطاق فرعي مع إسناد التكلفة (`gen_ai.cost_usd`) لكل `tenant_id` | تفعيل العينات الذكية (`Tail-Based Sampling`) للاحتفاظ بنسبة `100%` من الأخطاء والطلبات البطيئة عند الضغط العالي | مراقبة المتوسط الحسابي (`Mean`) وحده لأنه يخفي معاناة أبطأ `5%` من المستخدمين |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تشغّل تصدير الحمولات الكاملة للنصوص (`full prompt/completion capture`) ولا تجمع عشرات النطاقات الدقيقة داخل الحلقات الحسابية الضيقة (`tight inner loops`) في سكربتات التجارب الأولية السريعة أو عند معالجة طلبات فائقة التردد (`> 5000 RPS`) دون أخذ عينات ذكية (`Sampling`)؛ لأن تتبع كل خطوة مجهرية يضاعف استهلاك الذاكرة وكلفة تخزين السجلات. احتفظ بالتتبع الكامل على حدود المراحل المعمارية (`retrieve`، `rerank`، `gen_ai.chat`، `verify`) وبنسبة `100%` لطلبات الأخطاء وتجاوزات الكمون.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    ROOT["Root Span: rag.request<br/>trace_id (32-hex) · parent=None"] --> C1["Child 1: rag.retrieve<br/>qdrant_bm25_hybrid"]
    ROOT --> C2["Child 2: rag.rerank<br/>cross_encoder_v2"]
    ROOT --> C3["Child 3: gen_ai.chat<br/>gen_ai.system · model · tokens · cost"]
    ROOT --> C4["Child 4: rag.verify<br/>status=OK / ERROR + exception"]
    C1 & C2 & C3 & C4 --> PROC["PIISecretRedactingSpanProcessor<br/>Scrubs sk-/ghp_/hf_ + Saudi PII BEFORE export"]
    PROC --> MEM["InMemorySpanExporter (CI & Unit Tests)"]
    PROC --> JSONL["JsonlGenAISpanExporter (otel_genai_jsonl_v1 -> Station 19)"]
```

### 1. إحصاءات كمون الذيل (`p50`, `p95`, `p99`) ونسبة نقطة الاختناق

بفرض لدينا عينة أزمنة التنفيذ المرتّبة $L_s = \{t_1, t_2, \dots, t_N\}$ لنطاق التتبع $s$، يُحسب المئيني $q \in \{50, 95, 99\}$ عبر الاستيفاء الخطي القياسي (`numpy.percentile`):

$$P_q(s) = \text{Percentile}_q(L_s), \qquad \text{Share}_{p95}(s) = \frac{P_{95}(s)}{\sum_{k \in \mathcal{S}} P_{95}(k)} \times 100\%$$

وتُحدَّد **المرحلة الأبطأ (`Bottleneck Span`)** بأنها المرحلة ذات أعلى مساهمة في كمون الذيل:

$$s^* = \arg\max_{s \in \mathcal{S}} P_{95}(s)$$

### 2. تكلفة الاستدلال لكل نطاق `gen_ai.chat`

مع تسجيل عدادي `gen_ai.usage.input_tokens` ($T_{\text{in}}$) و`gen_ai.usage.output_tokens` ($T_{\text{out}}$) وأسعار النموذج لكل مليون رمز ($r_{\text{in}}, r_{\text{out}}$):

$$\text{Cost}_{\text{USD}} = \frac{T_{\text{in}} \cdot r_{\text{in}} + T_{\text{out}} \cdot r_{\text{out}}}{10^6}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب مفاتيح `sk-proj-` في السجلات** | ظهور مفاتيح OpenAI/Anthropic حقيقية داخل منصات المراقبة | استخدام نمط `sk_` بالشرطة السفلية فقط وإغفال الشرطات (`sk-proj-`, `sk-ant-`) | توحيد قواعد `REDACTION_RULES` لتغطية `sk-` و`sk_` و`ghp_` و`hf_` و`Bearer` داخل `SpanProcessor` |
| **2. تسرب بيانات `PDPL` عبر السمات المتأخرة** | تنقيح السمات الأولية فقط بينما تتسرّب سمات مضافة عبر `span.set_attribute()` | تنفيذ التنقيح في `on_start()` فقط دون إعادة البناء المنقّح في `on_end()` | بناء `ReadableSpan` منقّح للسمات والأحداث معاً داخل `on_end()` قبل استدعاء أي `SpanExporter` |
| **3. فقدان الشجرة الشاملة للطلب** | ظهور `rag.retrieve` و`gen_ai.chat` كنطاقات منفصلة بلا علاقة أب-ابن | فتح نطاقات مستقلة دون سياق `start_as_current_span()` متداخل | تضمين المراحل الفرعية داخل نطاق جذري واحد `rag.request` والتحقق من تطابق `trace_id` و`parent_span_id` |
| **4. أخطاء صامتة غير مرصودة في اللوحة** | فشل التحقق من الاستشهادات يعيد استثناءً لكن النطاق يظهر `UNSET` | نسيان استدعاء `record_exception()` و`set_status(StatusCode.ERROR)` | تسجيل الاستثناء وتعيين حالة `ERROR` على النطاق الفرعي والجذري عند الفشل |
| **5. إخفاء قفزات الكمون بالمتوسط** | المتوسط `380ms` بينما يشتكي المستخدمون من تجمّد يفوق `1.5s` | الاعتماد على `mean` وإهمال حساب `p95` و`p99` لكل مرحلة على حدة | تحليل التوزيع عبر `numpy.percentile` ورصد مساهمة `gen_ai.chat` في `p95` و`p99` |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/ai_tracer.py`](examples/ai_tracer.py) بنمطين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `google.colab.userdata` أولاً ثم متغيرات البيئة، ويتتبّع استدعاء `httpx` حقيقياً إلى `POST /v1/responses` داخل نطاق `gen_ai.chat` بمخطط `strict: true`.
- **الوضع المسجّل للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يعترض الطلبات عبر `respx.MockRouter` باستخدام [`examples/fixtures/recorded_telemetry_cassette.json`](examples/fixtures/recorded_telemetry_cassette.json) فوق `TracerProvider` حقيقي من `opentelemetry-sdk` ودون أي `time.sleep` مصطنع.

```bash
# تشغيل مختبر OpenTelemetry GenAI والتنقيح وتحليل p95/p99
PYTHONDONTWRITEBYTECODE=1 python3 examples/ai_tracer.py

# تشغيل بوابة اختبارات إثبات البناء (19 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_observability_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معيار OpenTelemetry GenAI وإحصاءات الذيل (25 دقيقة):** استيعاب شجرة `trace_id` و`parent_span_id` واصطلاحات `gen_ai.*`.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) وفحص النطاقات المتداخلة المصدّرة إلى الذاكرة و`JSONL`.
3. **معالج التنقيح قبل التصدير وتحليل نقطة الاختناق (30 دقيقة):** اختبار تنقيح المفاتيح الشرطية والبيانات السعودية وحساب `p50`/`p95`/`p99` عبر `numpy`.
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز `19/19` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعيارية أساسية
- [OpenTelemetry — Traces & Spans Concepts](https://opentelemetry.io/docs/concepts/signals/traces/) — المعيار المفتوح لبنية التتبع الموزّع وعلاقات النطاقات الأب والابن.
- [OpenTelemetry — GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — المواصفة القياسية لتوحيد سمات أنظمة الذكاء التوليدي.
- [OpenTelemetry — GenAI Span Attributes Specification](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) — التفصيل الرسمي لسمات `gen_ai.system` و`gen_ai.operation.name` و`gen_ai.usage.*` و`gen_ai.response.finish_reasons`.
- [OpenTelemetry Python — Instrumentation & SDK Guide](https://opentelemetry.io/docs/languages/python/instrumentation/) — دليل بناء `TracerProvider` و`SpanProcessor` والمصدّرات المخصصة بلغة Python.
- [Langfuse — Open-Source LLM Observability Docs](https://langfuse.com/docs) — توثيق منصة المراقبة مفتوحة المصدر لتتبع الطلبات وتحليل التكلفة والكمون في الإنتاج.
- [OpenLLMetry (Traceloop)](https://github.com/traceloop/openllmetry) — تطبيق OpenTelemetry المفتوح لتتبع استدعاءات النماذج اللغوية وقواعد المتجهات.

### شروحات مرئية مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تتبع سلسلة الاستدعاءات ومراقبة الأداء والكمون في أنظمة RAG الإنتاجية.*
- [Stanford Online — CS336: Language Modeling from Scratch (18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — *هندسة النماذج اللغوية وكفاءة الاستدلال والأنظمة الإنتاجية.*

[المحطة السابقة: حقن الأوامر والتحكم بالوصول](../13-prompt-injection-and-access-control/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: خدمة RAG متعددة الوسائط](../project-multimodal-rag-eval-suite/README.md)
