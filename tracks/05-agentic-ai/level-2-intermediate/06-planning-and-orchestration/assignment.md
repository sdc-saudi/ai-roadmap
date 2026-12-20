# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التخطيط والتنسيق (`Planning & Orchestration`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء منسّق مهام بالاعتماديات (`Task DAG`) يعتمد **الفرز الطوبولوجي وفق خوارزمية Kahn**، والتوازي الحقيقي عبر `asyncio.gather`، ورسماً بيانياً للحالة في `LangGraph StateGraph` مع إعادة تخطيط ديناميكية مهيكلة (`OpenAI strict: true` + `respx` VCR) وحماية كاملة ضد الدورات وتمرير الفشل.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_orchestration_checkpoint.py`](tests/test_orchestration_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **الفرز الطوبولوجي وفق خوارزمية Kahn** | `3 waves` + تسريع `> 1.5x` | توليد الموجات المتوازية وحساب تسريع المسار الحرج $T_{\text{serial}} / T_{\text{parallel}}$ |
| **كشف الدورات والمراجع المجهولة** | `ValueError` فوري | رفض الدورات الاعتمادية (`a -> b -> a`) وأي `depends_on` غير مسجّل قبل التنفيذ |
| **التوازي الفعلي عبر `asyncio.gather`** | `peak_concurrency == 2` | عبور حاجز `asyncio.Barrier(2)` داخل الموجة الأولى دون أي `sleep` مصطنع |
| **تمرير الفشل (`Failure Propagation`)** | `skipped_upstream_failed` | تخطي جميع العقد التابعة عند فشل `fetch_logs` وتعطيل إعادة التخطيط |
| **إعادة التخطيط الديناميكي عبر `LangGraph`** | `COMPLETED_AFTER_REPLAN` | استبدال `fetch_logs` الفاشلة بعقدة `fetch_backup_metrics` عبر شريط `respx` VCR وإتمام التقرير |
| **حراس إعادة التخطيط** | رفض الدورات + `max_replans` | إصدار `REPLAN_CYCLE_REJECTED` للخطط الدائرية و`REPLAN_EXHAUSTED` عند نفاد المحاولات |
| **تصدير مخطط `OpenAI strict: true`** | تحقق تكراري `100%` | خلو مخطط `ReplanDecision` من `default` وفرض `additionalProperties: false` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تدقيق التوازي والفرز الطوبولوجي وفق خوارزمية Kahn (10 دقائق)
افحص [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) وتأكد من:
1. كيف يفصل `ExecutionPlan.topological_waves()` العقد المستقلة إلى موجات مرتبة معجمياً ويكشف العقد الواقعة داخل دورة اعتمادية.
2. كيف يثبت اختبار `test_true_asyncio_gather_concurrency_inside_wave_without_sleep` أن مهام الموجة الأولى تتداخل زمنياً بالفعل عبر `asyncio.Barrier(2)`.

### المهمة 2 — تتبع حواف `LangGraph` وسيناريوهات شريط VCR (10 دقائق)
راجع [`examples/fixtures/recorded_replan_cassette.json`](examples/fixtures/recorded_replan_cassette.json) وشغّل [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) للتحقق من:
1. كيفية توجيه `route_after_wave` التدفق إلى `replan_node` عند فشل `fetch_logs` مع الحفاظ على مخرجات `fetch_deploy` المكتملة.
2. لماذا يتوقف الرسم البياني بأمان بحالة `REPLAN_CYCLE_REJECTED` في سيناريو `incident_replan_cyclic_invalid`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`build_escalated_incident_dag_challenge`):
1. أنشئ نسخة موسّعة من `ExecutionPlan` لحادث الرياض تضيف عقدة `notify_oncall` في الموجة الرابعة تعتمد على `draft_report`، وعقدة `archive_evidence` في الموجة الثالثة بالتوازي مع `draft_report` تعتمد على `correlate_root_cause`.
2. تحقق من أن **الفرز الطوبولوجي وفق خوارزمية Kahn** ينتج `4` موجات بالترتيب المتوقع (`notify_oncall` في الموجة الرابعة).
3. نفّذ الخطة عبر `orchestrate_plan_async` مع مُشغّلات غير متزامنة وتحقق من إكمال جميع العقد (`6 / 6`) وحساب التسريع بالمسار الحرج.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/dag_planner_orchestrator.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_orchestration_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة التالية

- [ ] تشغيل [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) وملاحظة لافتة `MODE=OFFLINE_VCR_CASSETTE` ونتائج المسارات الأربعة.
- [ ] اجتياز جميع `12` اختباراً في [`tests/test_orchestration_checkpoint.py`](tests/test_orchestration_checkpoint.py) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والانتقال إلى [**المحطة 07 — بروتوكول سياق النموذج MCP**](../07-mcp-concepts-and-servers/README.md).

[العودة إلى صفحة المحطة](README.md)
