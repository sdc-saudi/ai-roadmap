# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المراقبة والتعامل مع الحوادث (`Observability and Incident Handling`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من منظومة مراقبة الوكلاء عبر `opentelemetry-sdk` و`pydantic` و`numpy` و`SQLite WAL`: تنقيح البيانات الشخصية والأسرار قبل التصدير بحدود آمنة للست عشري، وكشف تذبذب الأدوات (`A->B->A->B` و`A->A->A`) وارتفاع تكلفة الدقيقة بساعة رتيبة قابلة للحقن وموجات حجب الحقن وشرائح `p50`/`p95`، وتطبيق التدرج المستمر `NORMAL -> DEGRADED_READ_ONLY -> FULL_HALT` الصامد بعد إعادة التشغيل مع تصدير تقرير الحادث المهيكل.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_observability_killswitch_checkpoint.py`](tests/test_observability_killswitch_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **خط قياس `OpenTelemetry GenAI` و`JSONL`** | مقاطع `ReadableSpan` حقيقية | بث جميع حقول `gen_ai.*` وتصديرها إلى الذاكرة وملف `.jsonl` بمعرّفات `32-hex` و`16-hex` |
| **معالج `PIIRedactingSpanProcessor` الآمن** | `0` أسرار أو هويات مسرّبة + سلامة الست عشري | حجب البريد والجوال والهوية/الإقامة والآيبان و`sk-proj-`/`sk-ant-`/`ghp_`/`hf_` دون المساس بمعرّف `trace_id` أو `SHA-256` |
| **كاشف تذبذب الأدوات وتكلفة الدقيقة والحقن** | كشف حتمي بدون `time.sleep` | رصد `A->B->A->B` و`A->A->A` وارتفاع `cost_per_min_usd` عبر `DeterministicClock` وموجة `injection_blocked` |
| **شرائح `numpy.percentile` ونسبة الأخطاء** | `p50`/`p95` دقيقة + حالة نافذة فارغة نظيفة | حساب `p50_latency_ms` و`p95_latency_ms` و`error_rate` ومعالجة النافذة الفارغة بسلاسة |
| **مفتاح الإيقاف الدائم (`SQLite WAL`)** | صمود الحالة بعد إعادة التشغيل | منع الكتابة والسماح بالقراءة في `DEGRADED_READ_ONLY` وإيقاف الجميع في `FULL_HALT` مع استعادة بشرية بمعرّف `operator_id` |
| **تصدير تقرير الحادث (`IncidentReport`)** | ملف `JSON` مهيكل كامل | تصدير `incident_id` و`severity` و`recommended_mode` و`triggers` و`telemetry_snapshot` و`runbook_steps` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تدقيق خط `OpenTelemetry` ومعالج التنقيح المسبق (10 دقائق)
افحص `PIIRedactingSpanProcessor` و`AgentTelemetryPipeline` في [`examples/observability_killswitch.py`](examples/observability_killswitch.py) وتأكد من:
1. أن جميع المقاطع تُنقَّح داخل `on_end()` قبل تمريرها إلى `InMemorySpanExporter` و`JsonlSpanExporter`.
2. أن تعبير الهوية الوطنية/الإقامة (`[12]\d{9}`) المحاط بحدود `(?<![A-Za-z0-9_])` لا يُفسد أي معرّف `trace_id` بطول `32` محرفاً ست عشرياً أو بصمة `SHA-256` بطول `64` محرفاً.

### المهمة 2 — التحقق من تدرج `SQLite WAL` وتكلفة الدقيقة (10 دقائق)
شغّل [`examples/observability_killswitch.py`](examples/observability_killswitch.py) وتحقق من:
1. أن حالة `DEGRADED_READ_ONLY` ترفض أداة الكتابة (`is_write=True`) وتسمح بأداة القراءة (`is_write=False`) عبر مسار `read_only_fallback`.
2. أن إنشاء نسخة جديدة من `PersistentKillSwitchStore(db_path)` يقرأ الحالة المحفوظة `FULL_HALT` دون فقدان، وأن `reset_mode` يرفض أي `operator_id` فارغ.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`incident_response_drill_challenge`):
1. أنشئ خط تتبع مع ساعة `DeterministicClock` ومخزن `PersistentKillSwitchStore` داخل مجلد مؤقت، وبث مقاطع تحتوي على حلقة أدوات متكررة `A -> A -> A` ومقطعين محجوبين بسبب حقن الأوامر (`injection_blocked=True`).
2. شغّل `AgentTelemetryAnalyzer.analyze_spans()` وطبّق النتيجة على المخزن وتأكد من انتقال الحالة إلى `FULL_HALT` ومنع أداتي القراءة والكتابة.
3. أعد تحميل المخزن من نفس ملف `SQLite` للتحقق من الصمود، ثم نفّذ `reset_mode("NORMAL", operator_id=..., reason=...)` وأعد قاموساً يلخص `severity` و`oscillation_runs` و`persisted_mode` و`recovered_mode`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/observability_killswitch.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_observability_killswitch_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 19

- [ ] استيعاب بث مقاطع `OpenTelemetry GenAI` (`gen_ai.*`) وتنقيحها المسبق عبر `PIIRedactingSpanProcessor`.
- [ ] التحقق من كشف تذبذب الأدوات وارتفاع تكلفة الدقيقة بساعة رتيبة وموجات حقن الأوامر دون أي `time.sleep`.
- [ ] التحقق من تدرج `NORMAL -> DEGRADED_READ_ONLY -> FULL_HALT` وصمود الحالة في `SQLite WAL` عبر إعادة التشغيل.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_observability_killswitch_checkpoint.py`](tests/test_observability_killswitch_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
