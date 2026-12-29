[المحطة السابقة: محركات استدلال النماذج اللغوية وتقديمها (vLLM وSGLang)](../15a-llm-inference-engines-and-serving/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع نظام مراقبة وتنبيهات انحراف النماذج](../project-monitoring-and-drift-alerts/README.md)

# المحطة 15 — عمليات النماذج اللغوية ومراقبة الاستدلال (`LLMOps & Inference Observability`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/15-llmops-and-inference-observability/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + خط رصد تدفقي حي عبر `FastAPI SSE` و`OpenTelemetry GenAI` مع معالج تنقيح `PDPL` وسجل `Prometheus` معزول |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` معايير الرصد القياسية `OpenTelemetry GenAI` وتوصية أواخر 2026 + `40 د` قياس زمن الانتظار في الطابور و`TTFT` و`ITL/TPOT` ونسبة ضربات التخزين المؤقت للبادئات عبر بث `SSE` حقيقي + `45 د` بناء `RedactingSpanProcessor` المنقّح لبيانات `PDPL` والأسرار مع حفظ معرّفات `OTel` السداسية وتصدير `JSONL` + `40 د` مقاييس `Prometheus` المعزولة وبوابة كشف تراجع إصدارات الأوامر وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 15a — محركات استدلال النماذج اللغوية وتقديمها (`vLLM` و`SGLang`)](../15a-llm-inference-engines-and-serving/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `opentelemetry-sdk>=1.28`، `prometheus-client>=0.21`، `pydantic>=2.9`، `httpx>=0.27`، `numpy>=1.26` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/llmops_observability.py`](examples/llmops_observability.py) · [`assignment.md`](assignment.md) · [`tests/test_llmops_observability_checkpoint.py`](tests/test_llmops_observability_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

رصد استدلال النماذج اللغوية (`LLMOps Observability`) لا يُقاس برقم كمون إجمالي واحد؛ فالمستخدم يشعر أولاً بزمن ظهور **أول رمز (`TTFT`)** المكوّن من زمن الانتظار في الطابور وزمن التمهيد (`Prefill`)، ثم يشعر بسلاسة تدفق النص عبر **الزمن بين الرموز (`ITL / TPOT`)**. في الوقت نفسه، يتطلب تشغيل عدة جهات مستفيدة (`Tenants`) وإصدارات أوامر (`Prompt Versions`) تتبع نسبة الرموز المعاد استخدامها من الذاكرة المؤقتة للبادئات (`cached_input_tokens`) وإسناد التكلفة بدقة دون تسريب أسرار السحابة أو بيانات نظام حماية البيانات الشخصية السعودي (`PDPL`) داخل التتبعات (`Traces`).

يبني [`examples/llmops_observability.py`](examples/llmops_observability.py) **منظومة رصد إنتاجية متكاملة** بدلاً من هياكل بيانات ثابتة:

1. **خدمة بث `FastAPI SSE` حية وعميل تدريجي (`StreamingASGITransport`):** تبث الرموز تدريجياً عبر `text/event-stream` مع ساعة افتراضية حتمية بلا أي `sleep`، وتقيس بدقة زمن الانتظار في الطابور (`queue_wait_ms`) و**`TTFT`** و**`ITL / TPOT`** ومعدل التوليد (`tok/s`) ونسبة ضربات التخزين المؤقت للبادئات (`prefix_cache_hit_ratio`).
2. **تتبع قياسي عبر `opentelemetry-sdk` ومعيار `gen_ai.*`:** ينشئ شجرة مقاطع تتبع أب-وابن (`llm.gateway.request` -> `llm.queue.wait` و`llm.sse.stream`) تحمل السمات القياسية (`gen_ai.system`، `gen_ai.request.model`، `gen_ai.usage.input_tokens`، `gen_ai.usage.cached_input_tokens`، `gen_ai.usage.output_tokens`، `gen_ai.server.time_to_first_token`، `gen_ai.server.time_per_output_token`).
3. **معالج تنقيح `PDPL` والأسرار الآمن للمعرّفات السداسية (`RedactingSpanProcessor`):** يعترض كل مقطع قبل التصدير إلى `InMemorySpanExporter` وملف `JSONL` فينقّح مفاتيح الواجهات (`sk-*`، `ghp_*`، `AKIA*`) والهويات الوطنية السعودية وأرقام الجوال و`IBAN` والبريد الإلكتروني بحدود تعبيرية صارمة (`(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])`) تحفظ معرّفات `trace_id` (`32` خانة سداسية) و`span_id` ومسارات الملفات بلا أي تشويه.
4. **مقاييس `Prometheus` في سجل معزول (`CollectorRegistry`) وبوابة كشف التراجع:** تسجل فئات التوزيع (`Buckets`) لزمن `TTFT` و`ITL` والانتظار في الطابور مع عدادات الرموز والتكلفة لكل عميل / جهة مستفيدة (`Tenant`) عبر المسار `/metrics` دون تلويث السجل العام، وتقارن `p95` بين `p-v1.0` و`p-v2.0` لكشف التراجع الناتج عن كسر التخزين المؤقت للبادئات.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الرصدي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **معيار التتبع (`Tracing`)** | **`OpenTelemetry SDK`** + اصطلاحات **`gen_ai.*` Semantic Conventions** | تصدير `OTLP` إلى **`Langfuse`** أو **`Arize Phoenix`** عند الحاجة لتقييم جودة الإجابات (`LLM-as-a-Judge`) بجانب التتبعات | تخزين نصوص الأوامر الكاملة في السجلات دون معالج تنقيح `PDPL` أو الاعتماد على صيغة احتكارية مغلقة |
| **المقاييس والتنبيهات (`Metrics`)** | **`Prometheus`** (فئات التوزيع `Histograms` لمؤشري `TTFT` و`ITL` + عدادات الرموز والتكلفة) + `Grafana` | `OpenTelemetry Metrics` عبر جامع `OTel Collector` الموحد عند إدارة عشرات الخدمات المصغرة | الاكتفاء بمتوسط الزمن الكلي (`Mean Latency`) مما يُخفي ذيل الكمون `p95/p99` وتجمد التوليد |
| **إسناد التكلفة (`Cost Attribution`)** | حساب تكلفة منفصلة للرموز غير المخزنة والمخزنة مؤقتاً (`cached_input_tokens`) والإخراج لكل جهة مستفيدة (`Tenant`) | ربط عدادات `llm_cost_usd_total` بنظام فواتير `FinOps` وتنبيهات ميزانية آلية | التسعير الموحد لكل رموز الإدخال مما يضلل قرارات تحسين التخزين المؤقت للبادئات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تحفظ محتوى نصوص الأوامر والإجابات الخام داخل مقاطع `OpenTelemetry` الإنتاجية (`100% sampling`) في الأنظمة المالية أو الصحية الخاضعة لنظام حماية البيانات الشخصية السعودي (`PDPL`)؛ في الإنتاج التنظيمي اجعل الإعداد الافتراضي تسجيل **البيانات الوصفية والعدادات فقط** (`tokens`، `TTFT`، `ITL`، `prompt_version`، `cost_usd`) مع تنقيح صارم وعينات محدودة (`Head/Tail Sampling`) عند الحاجة للتشخيص فقط.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    CLI["Async SSE Client<br/>StreamingASGITransport"] --> GW["FastAPI /v1/infer/stream<br/>Root Span: llm.gateway.request"]
    GW --> Q["Child Span: llm.queue.wait"]
    Q --> SSE["Child Span: llm.sse.stream<br/>gen_ai.server.time_to_first_token"]
    SSE --> RED["RedactingSpanProcessor<br/>Hex-Safe PDPL & Secret Scrubbing"]
    RED --> EXP["InMemory + JSONL Span Exporters"]
    CLI --> PROM["Isolated CollectorRegistry<br/>/metrics Histograms & Counters"]
```

### المعادلات الحاكمة لمؤشرات الاستدلال والتخزين المؤقت للبادئات والتكلفة

1. **تفكيك زمن أول رمز (`TTFT`) والزمن بين الرموز (`ITL / TPOT`):**
   ينقسم `TTFT` إلى زمن انتظار في الطابور $T_{\text{queue}}$ وزمن التمهيد $T_{\text{prefill}}$ (الذي يتقلص طردياً مع ارتفاع `cached_input_tokens`)، بينما يُحسب متوسط الزمن بين الرموز لعدد $N_{\text{out}} > 1$ من الرموز كالآتي:

$$\text{TTFT} = T_{\text{queue}} + T_{\text{prefill}}(N_{\text{in}} - N_{\text{cached}}), \qquad \text{ITL}_{\text{mean}} = \frac{t_{N_{\text{out}}} - t_1}{N_{\text{out}} - 1}, \qquad \text{Throughput} = \frac{N_{\text{out}} - 1}{t_{N_{\text{out}}} - t_1}$$

2. **نسبة ضربات التخزين المؤقت للبادئات والتكلفة الفعلية لكل جهة مستفيدة (`Tenant`):**

$$r_{\text{cache}} = \frac{N_{\text{cached}}}{N_{\text{in}}}, \qquad C_{\text{USD}} = \frac{N_{\text{in}} - N_{\text{cached}}}{1000}\,p_{\text{in}} + \frac{N_{\text{cached}}}{1000}\,p_{\text{cached}} + \frac{N_{\text{out}}}{1000}\,p_{\text{out}}$$

3. **بوابة كشف تراجع إصدار الأوامر (`p95 Regression Gate`):**

$$\Delta_{\text{TTFT}} = \frac{\text{TTFT}_{p95}(\text{candidate}) - \text{TTFT}_{p95}(\text{baseline})}{\text{TTFT}_{p95}(\text{baseline})} \times 100\%$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضاعف `TTFT` والفاتورة بعد ترقية قالب الأوامر (`p-v2.0`)** | هبوط `avg_cache_hit_ratio` من `0.75` إلى `0.0` وقفزة `ttft_p95_ms` | إضافة متغير ديناميكي في بداية موجه النظام كسر إعادة استخدام البادئة (`Prefix Cache`) | تثبيت البادئة المشتركة في المقدمة وربط بوابة `detect_prompt_regression()` بخط `CI/CD` |
| **2. تسرب أرقام هويات `PDPL` أو مفاتيح `sk-*` في لوحات التتبع** | ظهور بيانات عملاء حقيقية داخل `Jaeger/Tempo/JSONL` | تمرير النص الخام مباشرةً إلى `span.set_attribute()` بلا معالج تنقيح | إلزام تمرير كل المصدرين عبر `RedactingSpanProcessor` واختبار التنقيح آلياً في `pytest` |
| **3. تدمير روابط التتبع الموزع (`Broken Trace Correlation`)** | تعذّر ربط `trace_id` بين البوابة ومحرك الاستدلال | تطبيق تعبيرات تنقيح أرقام عامة تلتهم أرقاماً داخل سلاسل `trace_id` السداسية | استخدام حدود تعبيرية صارمة `(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])` واختبار سلامة `32-hex` |
| **4. خطأ `Duplicated timeseries in CollectorRegistry` في الاختبارات** | فشل اختبارات `pytest -n auto` عند تكرار تهيئة الخدمة | تسجيل `Histogram/Counter` داخل السجل العام `prometheus_client.REGISTRY` | إنشاء `CollectorRegistry()` معزول لكل نسخة من `LLMOpsMetrics` |
| **5. تضخم عدد السلاسل الزمنية (`Prometheus Cardinality Explosion`)** | نفاد ذاكرة خادم `Prometheus` وتباطؤ استعلامات `Grafana` | وضع `trace_id` أو `user_id` كوسم (`label`) في مقاييس `Prometheus` | حصر وسوم `Prometheus` في أبعاد منخفضة التعدد (`model`، `prompt_version`، `tenant_id`) وإبقاء `trace_id` داخل `OpenTelemetry` |

---

## التطبيق العملي (`Colab` + محلياً)

يشغّل [`examples/llmops_observability.py`](examples/llmops_observability.py) خط رصد `SSE` كاملاً عبر `FastAPI` و`OpenTelemetry SDK` و`Prometheus` داخل مجلد مؤقت معزول، ويثبت تنقيح بيانات `PDPL` مع حفظ معرّفات `trace_id` السداسية وكشف تراجع `p-v2.0` أمام `p-v1.0`.

```bash
# 1. تشغيل خط رصد LLMOps محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/llmops_observability.py

# 2. تشغيل بوابة إثبات البناء (12 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llmops_observability_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية رصد `LLM` ومعيار `OpenTelemetry GenAI` (25 دقيقة):** استيعاب الفرق بين `TTFT` و`ITL` و`queue_wait` و`cached_input_tokens`.
2. **تجربة البث `SSE` والسمات القياسية `gen_ai.*` في [`notebook.ipynb`](notebook.ipynb) (40 دقيقة):** تتبع شجرة المقاطع أب-وابن وقياس أثر التخزين المؤقت للبادئات.
3. **تنقيح `PDPL/Secrets` وتدقيق `Prometheus` المعزول (45 دقيقة):** فحص ملف `JSONL` المصدر ومخرجات `/metrics` وفئات التوزيع (`Buckets`).
4. **واجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [OpenTelemetry — Observability Primer (Traces & Metrics)](https://opentelemetry.io/docs/concepts/observability-primer/) — المرجع الأساسي لبناء مقاطع التتبع (`Spans`) وفئات التوزيع (`Histograms`) ومؤشرات الرصد.
- [OpenTelemetry — Semantic Conventions for Generative AI (`gen_ai.*`)](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — المواصفة القياسية الرسمية لوسوم النماذج اللغوية (`TTFT`، `TPOT`، استهلاك الرموز).
- [OpenTelemetry Python SDK — Instrumentation Docs](https://opentelemetry.io/docs/languages/python/instrumentation/) — دليل تجهيز خدمات بايثون بمعالجات `SpanProcessor` والمصدّرين المخصصين.
- [Prometheus Python Client Documentation](https://prometheus.github.io/client_python/) — التوثيق الرسمي لإنشاء سجلات `CollectorRegistry` معزولة ومقاييس `Histogram` و`Counter`.
- [vLLM Design Docs — Production Prometheus Metrics](https://docs.vllm.ai/en/latest/design/metrics/) — خريطة مقاييس الإنتاج الفعلية في `vLLM` لمؤشرات `TTFT` و`ITL` والطوابير والتخزين المؤقت للبادئات.

### شروحات مرئية منتقاة (YouTube)
- [Agenta AI — LLM Observability with OpenTelemetry - Ultimate Guide](https://www.youtube.com/watch?v=crEyMDJ4Bp0) *(EN)* — شرح عملي لتجهيز خدمات النماذج اللغوية بمقاطع `OpenTelemetry` وقياس الكمون والتكلفة.
- [Arize AI — How to Set Up LLM Tracing in Minutes with OpenTelemetry](https://www.youtube.com/watch?v=GRuItd_7raY) *(EN)* — تطبيق مباشر لتتبع طلبات النماذج اللغوية ومعايير التسمية الدلالية.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — هندسة النماذج اللغوية وكفاءة الاستدلال والأنظمة الإنتاجية.

[المحطة السابقة: محركات استدلال النماذج اللغوية وتقديمها (vLLM وSGLang)](../15a-llm-inference-engines-and-serving/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع نظام مراقبة وتنبيهات انحراف النماذج](../project-monitoring-and-drift-alerts/README.md)
