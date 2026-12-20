# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التتبع والمراقبة اللحظية للأنظمة

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء منظومة تتبع حقيقية فوق `opentelemetry-sdk` بشجرة نطاقات متداخلة (`rag.request` -> `rag.retrieve`، `rag.rerank`، `gen_ai.chat`، `rag.verify`)، وتطبيق اصطلاحات `OpenTelemetry GenAI Semantic Conventions`، ومعالج تنقيح `SpanProcessor` يحجب المفاتيح الشرطية والبيانات السعودية الحساسة قبل التصدير، وتحليل `p50`/`p95`/`p99` الدقيق عبر `numpy`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_observability_checkpoint.py`](tests/test_observability_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **شجرة النطاقات المتداخلة (`OTel Tree`)** | `5` نطاقات مترابطة | تطابق `trace_id` (`32-hex`) وربط `parent_span_id` (`16-hex`) لكل نطاق فرعي بالنطاق الجذري `rag.request` |
| **اصطلاحات `OpenTelemetry GenAI`** | `6/6` سمات قياسية | وجود `gen_ai.system` و`gen_ai.operation.name` و`gen_ai.request.model` و`gen_ai.usage.input_tokens` و`gen_ai.usage.output_tokens` و`gen_ai.response.finish_reasons` |
| **تنقيح المفاتيح الشرطية والبيانات السعودية** | `0` تسريب في المصدّرين | حجب `sk-` و`sk-proj-` و`sk-ant-` و`ghp_` و`hf_` والجوال `+966`/`05` والهوية `1/2xxxxxxxxx` و`IBAN SA...` والبريد قبل التصدير إلى `InMemory` و`JSONL` |
| **مخطط التصدير `otel_genai_jsonl_v1`** | جاهز للمحطة `19` | كتابة سطور `JSONL` متوافقة مع `ExportedSpanRecord` في الذاكرة وعلى القرص |
| **تتبع الأخطاء والاستثناءات** | `status == ERROR` | تسجيل الاستثناء داخل `rag.verify` وتحديث حالة `rag.verify` و`rag.request` إلى `ERROR` |
| **تحليل `p50`/`p95`/`p99` ونقطة الاختناق** | تطابق `numpy.percentile` | حساب المئينيات بدقة وتحديد `gen_ai.chat` بوصفها المرحلة الأبطأ بنسبة مساهمة تفوق `80%` |
| **عقود `strict: true` وزمن التنفيذ** | `< 5s` بصفر `time.sleep` | اجتياز `19/19` اختباراً حتمياً بصفر تحذيرات ودون اتصال شبكي خارجي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة شجرة النطاقات ومعالج التنقيح قبل التصدير (10 دقائق)
افحص `PIISecretRedactingSpanProcessor` و`ObservableRAGTracer` في [`examples/ai_tracer.py`](examples/ai_tracer.py)، وتأكد من الآتي:
1. المعالج ينشئ نسخة `ReadableSpan` منقّحة للسمات والأحداث معاً داخل `on_end()` قبل تمريرها إلى `InMemorySpanExporter` و`JsonlGenAISpanExporter`.
2. جميع القواعد في `REDACTION_RULES` تغطي المفاتيح الشرطية (`sk-proj-` و`sk-ant-`) وليس `sk_` وحدها، بالإضافة للبيانات السعودية (`PDPL`).

### المهمة 2 — التحقق من مخطط `JSONL` وحسابات `p50`/`p95`/`p99` (15 دقيقة)
1. افحص `ExportedSpanRecord` و`JsonlGenAISpanExporter` وتأكد من مطابقة المخطط `otel_genai_jsonl_v1` لتمكين تحليله لاحقاً في المحطة `19`.
2. تتبّع `analyze_sample_traces_file()` وتأكد من استخدام `numpy.percentile` لحساب `p50` و`p95` و`p99` ونسبة مساهمة كل مرحلة في كمون الذيل.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ كائن `ObservableRAGTracer(force_offline=True)` ونفّذ طلباً يحوي مفتاح `sk-ant-api03-demo12345678` ورقم إقامة `2123456789` وتأكد من خلو مخرجات `jsonl_exporter.to_jsonl()` منهما تماماً.
2. فعّل `simulate_verify_error=True` والتقط الاستثناء `ValueError` ثم تحقق أن حالة النطاقين `rag.verify` و`rag.request` هي `"ERROR"`.
3. استدعِ `analyze_span_latencies()` على بيانات مخصصة وتأكد أن `bottleneck_span` يطابق المرحلة ذات أعلى `p95_ms`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/ai_tracer.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_observability_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى الثالث

- [ ] تشغيل [`examples/ai_tracer.py`](examples/ai_tracer.py) والتحقق من شجرة `5` نطاقات `OpenTelemetry` وخلوها التام من أي سر أو بيانات شخصية.
- [ ] اجتياز جميع اختبارات [`tests/test_observability_checkpoint.py`](tests/test_observability_checkpoint.py) (`19/19`) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من تتبع الأخطاء وحساب `p95`/`p99`.

[العودة إلى صفحة المحطة](README.md)
