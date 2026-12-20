# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | سير العمل الوكيلي المركب

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من أنماط `Anthropic` الخمسة لسير العمل الوكيلي المركب بشكل غير متزامن عبر `httpx.AsyncClient` و`Pydantic v2` و`respx` مع بوابات تحقق برمجية وقاطع دائرة صارم.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء المعايير التالية آلياً في [`tests/test_composable_workflows_checkpoint.py`](tests/test_composable_workflows_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صرامة المخططات المتداخلة** | `strict: true` | تطبيق `enforce_openai_strict_schema()` تكرارياً على الجذر وعلى `$defs.WorkerTaskSpec` دون مفاتيح `default` أو مرفقات لعقدة `$ref` |
| **النمط 1: بوابة التسلسل** | `Fail-Fast` + `1 Repair` | إيقاف التسلسل قبل الخطوة الثانية عند `allow_repair=False`، واستعادة النجاح بعد محاولة إصلاح واحدة عند `allow_repair=True` |
| **النمط 2: توجيه الطبقات** | `100% enforced` | توجيه `billing_faq` إلى `tier_fast` وتوجيه `security_escalation` إلى `tier_reasoning` مع رفض خفض الطبقة عبر `@model_validator` |
| **النمط 3: التوازي (تقسيم وتصويت)** | `Speedup > 2.5x` + نصاب | دمج 3 مراجعين عبر `asyncio.gather` بتسريع يتجاوز `2.5x`، والتحقق من نصاب الأغلبية في حالتي القبول (`2/3`) والرفض (`1/3`) |
| **النمط 4: المنسق والعمال** | `5 HTTP calls` | تخطيط `3` عمال ديناميكياً وتنفيذهم بالتوازي ثم دمجهم في `SynthesizedReport` واحد |
| **النمط 5: المقيّم والمحسّن** | تقارب + قاطع دائرة | التقارب في المحاولة الثانية (`0.58 -> 0.93`) وتفعيل `stopped_by_circuit_breaker=True` عند `max_iterations=2` في الحالة المتعثرة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة الأنماط الخمسة وبوابات الحماية (10 دقائق)
افحص [`examples/composable_workflows.py`](examples/composable_workflows.py) وتأكد من فهمك الدقيق لما يلي:
1. كيف تمنع دالة `validate_chain_gate()` تسريب عناوين `10.x.x.x` ومفاتيح `sk-...` قبل الوصول إلى خطوة النشر؟
2. لماذا تفرض دالة `run_parallel_voting()` عدداً فردياً للمصوتين (`num_voters >= 3` وفردي)؟
3. كيف يحمي قاطع الدائرة (`max_iterations`) حلقة `run_evaluator_optimizer()` من استنزاف الميزانية عندما يتوقف المقيّم عند `score = 0.54`؟

### المهمة 2 — التحقق من بوابة الاختبارات الآلية (8 دقائق)
شغّل العرض التطبيقي وحزمة الاختبارات (`12` اختباراً) من داخل مجلد المحطة وتأكد من اجتيازها بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/composable_workflows.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_composable_workflows_checkpoint.py
```

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. ابنِ دالة `build_voting_reliability_and_gate_challenge()` تحسب احتمال نجاح قرار التصويت بالنصاب $P_{\text{vote}}(n, p)$ عبر المعادلة التوافقية لقيم $n \in \{1, 3, 5\}$ عند $p = 0.85$ باستخدام `math.comb`.
2. أضف قاعدة فحص إضافية لبوابة السلسلة ترفض أي مسودة تتضمن عنوان بريد إلكتروني داخلي (`@internal.local`) وتختبرها على مسودة سليمة ومسودة مخالفة.
3. تحقق من ارتفاع موثوقية التصويت بدقة مع زيادة $n$ (`P(1) < P(3) < P(5)`).

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `02`

- [ ] تشغيل [`examples/composable_workflows.py`](examples/composable_workflows.py) والتحقق من نجاح الأنماط الخمسة وظهور شعار `MODE=OFFLINE_VCR_CASSETTE`.
- [ ] اجتياز جميع اختبارات [`tests/test_composable_workflows_checkpoint.py`](tests/test_composable_workflows_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) وحساب موثوقية النصاب لقيم $n \in \{1, 3, 5\}$.
- [ ] التمييز الواضح بين متى تختار `Sectioning` مقابل `Voting` ومتى توقف حلقة `Evaluator-Optimizer` بقاطع الدائرة.

[العودة إلى صفحة المحطة](README.md)
