# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تقييم وتتبع مسارات الوكلاء (`Agent Evaluation and Tracing`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** توحيد والتحقق من جميع مقاييس التتبع والتقييم المعمارية في المحطة 13: زمن المسار الحرج (`critical_path_ms`) عبر الفروع المتوازية مقارنة بالجمع الساذج، ونسبة نجاح الأدوات (`tool_ok_rate`)، وكشف النطاقات اليتيمة (`find_orphan_spans`)، ودقة واستدعاء الأدوات (`tool_precision` و`tool_recall`)، وكفاءة الخطوات (`step_efficiency`)، والحجب المسبق للبيانات الحساسة (`PIIRedactingSpanProcessor`)، ومئينات `p50`/`p95` عبر `numpy.percentile`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_agent_tracing_checkpoint.py`](tests/test_agent_tracing_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **معرّفات وسمات OpenTelemetry GenAI** | `32-hex` / `16-hex` + `gen_ai.*` | إصدار معرّفات حقيقية من `opentelemetry-sdk` مع سمات `gen_ai.system` و`gen_ai.request.model` و`gen_ai.operation.name` و`gen_ai.usage.*` |
| **زمن المسار الحرج (`critical_path_ms`)** | `665.0 ms` مقابل `800.0 ms` | إثبات أن التوازي بين `get_order` (`60 ms`) و`search_kb` (`140 ms`) و`check_inventory` (`90 ms`) يضيف `140 ms` لا `290 ms` |
| **نسبة نجاح الأدوات (`tool_ok_rate`)** | `1.000` نظيف / `0.667` صاخب | كشف تراجع `tool_ok_rate` إلى `0.667` عند فشل `wrong_weather_tool` مع حساب `tool_precision` و`tool_recall` و`step_efficiency` |
| **كشف النطاقات اليتيمة (`find_orphan_spans`)** | `[]` للمسار السليم | إرجاع قائمة فارغة في المسار السليم والتقاط `span_id` لأي نطاق تتبع يشير إلى `parent_span_id` مفقود |
| **حجب PII والأسرار بحدود hex آمنة** | `0` تسرب + سلامة `SHA-256` | حجب `sk-proj-*` و`sk-ant-*` و`ghp_*` و`hf_*` والهوية والجوال والآيبان والبريد دون إتلاف `trace_id` أو بصمة `SHA-256` |
| **تصدير Langfuse JSONL ومئينات `numpy`** | `p50` و`p95` دقيقة | كتابة سطور JSONL صالحة من نوع `GENERATION`/`SPAN` وحساب `p50`/`p95` عبر `numpy.percentile` مع ساعة حتمية بلا `time.sleep` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل المسار الحرج عبر الأدوات المتوازية (10 دقائق)
افحص `compute_critical_path_ms()` في [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) وتحقق من:
1. كيف يحسب `OTelAgentTracerHarness.run_parallel_clean_trace()` زمن `critical_path_ms == 665.0` بينما يبلغ مجموع الأوراق `leaf_sum_ms == 800.0` (معامل تسريع `1.203x`)، وكيف يحدد `search_kb` ضمن `critical_path_spans` دون `get_order`.
2. كيف يتعامل المحرك مع فرعين متوازيين متداخلين يحتوي أحدهما على خطوتين تسلسليتين (`40 ms + 70 ms = 110 ms`) أمام فرع موازٍ (`95 ms`).

### المهمة 2 — التحقق من `tool_ok_rate` و`find_orphan_spans` وحجب PII (10 دقائق)
شغّل [`examples/agent_tracer_evaluator.py`](examples/agent_tracer_evaluator.py) وراجع:
1. هبوط `tool_ok_rate` و`tool_precision` و`step_efficiency` في المسار الصاخب (`run_noisy_trace`) إلى `0.667` رغم تحقق `task_success == 1.0`.
2. كشف النطاق اليتيم عبر `find_orphan_spans()` عند حقن `SpanRecord` يحمل `parent_span_id` غير موجود.
3. تحقق `PIIRedactingSpanProcessor` من حجب الأسرار والبيانات السعودية قبل تصدير JSONL مع بقاء `agent.request.sha256` سليماً تماماً.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`critical_path_and_orphan_audit_challenge`):
1. أنشئ قائمة `SpanRecord` تمثّل تشغيلاً لوكيل فيه أداة واحدة فاشلة (`status="error"`) وفرعان متوازيان (`120 ms` مقابل `45 ms`) ونطاق تتبع يتيم واحد (`parent_span_id` مفقود).
2. استدعِ `TraceEvaluator.evaluate_trace(...)` و`find_orphan_spans(...)` وتأكد من:
   - اكتشاف النطاق اليتيم بدقة.
   - أن `critical_path_ms` أقل من `leaf_sum_ms`.
   - حساب `tool_ok_rate` و`tool_precision` و`step_efficiency`.
3. شغّل `TraceEvaluator.summarize_batch(...)` على `5` تشغيلات بساعة `DeterministicClock` وأرجع `critical_path_p95_ms`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_tracer_evaluator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_agent_tracing_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 14

- [ ] التحقق من بناء شجرة نطاقات التتبع بسمات `gen_ai.*` ومعرّفات OpenTelemetry الحقيقية (`32-hex` و`16-hex`).
- [ ] التحقق من دقة `critical_path_ms` أمام `leaf_sum_ms` و`tool_ok_rate` و`find_orphan_spans` ومئينات `p50`/`p95`.
- [ ] التحقق من حجب الأسرار والبيانات السعودية قبل التصدير دون إتلاف `trace_id` أو `SHA-256`.
- [ ] اجتياز جميع `13` اختباراً في [`tests/test_agent_tracing_checkpoint.py`](tests/test_agent_tracing_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
