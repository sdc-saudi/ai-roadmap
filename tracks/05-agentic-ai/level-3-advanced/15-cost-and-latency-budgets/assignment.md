# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | ميزانيات التكلفة وزمن الاستجابة (`Cost and Latency Budgets`)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من حاكم الميزانية وزمن الاستجابة `BudgetGovernor` عبر `tiktoken` (`o200k_base`) و`numpy.percentile` وساعة رتيبة قابلة للحقن: فصل رموز المدخلات غير المخزّنة والمخزّنة مؤقتاً (بخصم `50%–90%`) ورموز الاستدلال والمخرجات، وإثبات أن **خفض** `soft_downgrade_ratio` من `0.75` إلى `0.50` يُبكّر التحويل من `frontier/high` إلى `fast/low` ويزيد نسبة التوفير، مع فرض قواطع الدائرة الصلبة (`HARD_COST_CAP_EXCEEDED` و`LATENCY_SLA_EXCEEDED` و`TTFT_SLA_EXCEEDED`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_budgets_checkpoint.py`](tests/test_budgets_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عدّ الرموز الدقيق (`tiktoken`)** | عدّ عربي وإنجليزي حتمي | تشغيل `TokenCounter("o200k_base")` مع بديل حتمي في البيئات المعزولة |
| **خصم التخزين المؤقت ورموز الاستدلال** | خصم `75%` على `frontier` | حساب `cached_input_tokens` و`cache_savings_usd` وفصل تسعير `reasoning_tokens` عن المخرجات |
| **اتساق خفض `soft_downgrade_ratio` (`0.75 -> 0.50`)** | توفير أعلى + إتمام `COMPLETED` | إثبات أن خفض العتبة من `0.75` إلى `0.50` يخفض `downgraded_at_step` ويزيد `savings_percent` و`latency_reduction_percent` |
| **قواطع الدائرة الصلبة (`Hard Caps`)** | إيقاف حتمي دون تجاوز السقف | تفعيل `HARD_COST_CAP_EXCEEDED` و`LATENCY_SLA_EXCEEDED` و`TTFT_SLA_EXCEEDED` و`TOKEN_CAP_EXCEEDED` و`STEP_CAP_EXCEEDED` |
| **إحصائيات الأسطول (`numpy.percentile`)** | `p95 >= p50 > 0` | حساب `ttft_p50_ms` و`ttft_p95_ms` و`e2e_latency_p50_ms` و`e2e_latency_p95_ms` و`cost_p50_usd` و`cost_p95_usd` |
| **مخطط `strict: true` وحجب `DLP` الآمن** | `0` مفاتيح `default` + سلامة `trace_id` | تطبيق الإغلاق التكراري على تقارير التوفير وحجب الأسرار والهوية والجوال دون إتلاف `trace_id` أو `SHA-256` |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص محاسبة `tiktoken` وخصم التخزين المؤقت (8 دقائق)
افحص `compute_step_cost_usd` و`BudgetGovernor.record_measured_step` في [`examples/budget_controller.py`](examples/budget_controller.py) وتأكد من:
1. أن الخطوة الأولى تهيئ البادئة الساكنة (`prefix_cache_hit=False`) بينما تستفيد الخطوات `2..N` من خصم التخزين المؤقت (`75%` على `frontier` و`50%` على `fast`).
2. أن `reasoning_tokens` تتقلص تلقائياً عند الانتقال من `frontier/high` (`380` رمزاً) إلى `fast/low` (`70` رمزاً).

### المهمة 2 — التحقق من خفض `soft_downgrade_ratio` من `0.75` إلى `0.50` وقواطع الدائرة (7 دقائق)
شغّل [`examples/budget_controller.py`](examples/budget_controller.py) وراجع:
1. كيف يحقق خفض `soft_downgrade_ratio` من `0.75` إلى `0.50` توفيراً أعلى في التكلفة وزمن الاستجابة مقارنةً بخط الأساس `frontier` الخالص مع بقاء الحالة `COMPLETED`.
2. كيف يوقف قاطع الدائرة الصلب حلقة مكونة من `12` خطوة قبل تجاوز سقف الكلفة أو الكمون.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`budget_sla_tuning_challenge`):
1. شغّل حمل العمل المكوّن من `5` خطوات تحت ثلاث عتبات تخفيض ناعم (`0.75` و`0.50` و`0.30`) وقارن `build_savings_report` للثلاثة للتأكد من ارتفاع `savings_percent` طردياً مع خفض العتبة.
2. أنشئ خطوة بطيئة البث (`ttft_override_ms=850.0`) تحت `max_step_ttft_ms=500.0` وتحقق من توقفها فوراً برمز `TTFT_SLA_EXCEEDED`.
3. احسب ملخص الأسطول `compute_sla_percentiles` للتشغيلات الثلاثة وأعد قاموساً منظماً يتضمن `savings_075` و`savings_050` و`ttft_stop_status` و`e2e_p95_ms`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/budget_controller.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_budgets_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى المتقدم

- [ ] فهم ومحاسبة أوعية الرموز الأربعة (`uncached` و`cached` و`reasoning` و`output`) عبر `tiktoken`.
- [ ] التحقق من أن خفض `soft_downgrade_ratio` من `0.75` إلى `0.50` يُبكّر التخفيض ويزيد الوفورات.
- [ ] التحقق من قواطع الدائرة الصلبة لحدود `cost` و`e2e` و`TTFT` وتوزيعات `p50`/`p95` عبر `numpy.percentile`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_budgets_checkpoint.py`](tests/test_budgets_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
