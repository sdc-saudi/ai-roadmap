# واجب إثبات البناء — المحطة 15: عمليات النماذج اللغوية ومراقبة الاستدلال (`LLMOps & Inference Observability`)

> **المدة المقترحة:** 35–40 دقيقة · **المستوى:** المتقدم (`Advanced`)
> **الهدف:** بناء بوابة تدقيق إطلاق إصدار أمر (`Prompt Release Gate`) تدمج رصد `TTFT` و`ITL` ونسبة ضربات التخزين المؤقت للبادئات (`cached_input_tokens`) مع حدود ميزانية الجهات المستفيدة (`Tenants`) والتحقق من خلو ملفات التتبع من تسريبات `PDPL`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/llmops_observability.py`](examples/llmops_observability.py) وافحص ملخص `p-v1.0` مقابل `p-v2.0`، وتوزيع التكلفة لكل عميل / جهة مستفيدة (`Tenant`)، ونتيجة بوابة التراجع.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`12` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llmops_observability_checkpoint.py
   ```

### المهمة 2 — التحقق من تنقيح `PDPL` وسلامة `OpenTelemetry` و`Prometheus`
1. فحص ملف `llmops_spans.jsonl` الناتج عن تشغيل `run_observability_lab()` للتأكد من وجود `3` مقاطع لكل طلب (`llm.gateway.request`، `llm.queue.wait`، `llm.sse.stream`) مع معرّف `trace_id` سداسي سليم من `32` خانة.
2. تحقق من اختفاء الهوية الوطنية السعودية (`1098765432`) ورقم الجوال (`+9665...`) و`IBAN` ومفتاح `sk-proj-*` من كل من `InMemorySpanExporter` وملف `JSONL`.

### المهمة 3 — إكمال تحدي بوابة إطلاق إصدار الأوامر في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `evaluate_prompt_release_gate(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تقارن `candidate_version` أمام `baseline_version` عبر `stack.detect_prompt_regression()`.
2. تتحقق أن متوسط نسبة ضربات التخزين المؤقت للبادئات (`avg_cache_hit_ratio`) للنسخة المرشحة لا يقل عن `min_cache_hit_ratio`.
3. تتحقق من قائمة الجهات المستفيدة (`Tenants`) المتجاوزة لسقف `budget_limit_usd` عبر `stack.cost_by_tenant()`.
4. ترجع `{"promote": bool, "regression_status": str, "over_budget_tenants": list[str], "reasons": list[str]}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] قياس `queue_wait_ms` و`ttft_ms` و`mean_itl_ms` و`output_tokens_per_sec` عبر بث `SSE` حقيقي دون أي `sleep`.
- [ ] التحقق من وجود سمات `gen_ai.*` القياسية وهيكلة الأب-والابن في مقاطع `OpenTelemetry`.
- [ ] تنقيح بيانات `PDPL` والأسرار في `RedactingSpanProcessor` دون المساس بمعرّفات `trace_id` السداسية أو مسارات الملفات.
- [ ] عزل مقاييس `Prometheus` داخل `CollectorRegistry` مخصص دون تلويث السجل العام.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llmops_observability_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف في `LLMOpsMetrics` مقياس `Histogram` جديداً باسم `llm_prefix_cache_hit_ratio` بفئات توزيع (`Buckets`) `(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)`، وأثبت ظهوره في مخرجات `/metrics` عبر اختبار حتمي جديد.

---

[العودة إلى صفحة المحطة 15](README.md)
