# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تنسيق الوكلاء المتعددين (`Multi-Agent Coordination`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** مقارنة الوكيل الواحد المرجعي ضد رسم `LangGraph StateGraph` متعدد الوكلاء (`Orchestrator-Workers + Evaluator-Optimizer`)، وقياس انجراف فقدان السياق $D_{\text{ctx}}$ وعامل تضخم الرموز $\alpha_{\text{tok}}$ عبر `tiktoken` ومكسب الدقة $\Delta\text{Acc}$، والتحقق من التصعيد الحتمي عند `max_rounds` وبطاقات `A2A AgentCard`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_multi_agent_checkpoint.py`](tests/test_multi_agent_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **أولوية الوكيل الواحد في المهام البسيطة** | `single_agent` | تحقيق دقة `1.00` في `t1_simple_sla_lookup` بعدد رموز أقل بكثير من النظام متعدد الوكلاء ($\alpha_{\text{tok}} > 1.3\times$) |
| **حلقة `Evaluator-Optimizer` عبر `LangGraph`** | `rounds_used == 2` | اكتشاف غياب `clearance_window_sec=5` في الجولة 1 وإصلاحه في الجولة 2 بمكسب $\Delta\text{Acc} > +0.20$ |
| **صفر انجراف في التسليم المهيكل** | $D_{\text{ctx}} = 0.00$ مقابل $> 0.50$ | إثبات احتفاظ `HandoffPacket` المهيكل بجميع الحقائق مقارنةً بفقدان نصفها على الأقل في الوضع النثري |
| **التصعيد الحتمي عند سقف الجولات** | `escalated_max_rounds` | إنهاء مهمة `t4_unresolvable_escalation` تلقائياً عند `max_rounds=3` دون أي حلقة لانهائية |
| **عقود `A2A` و`OpenAI strict: true`** | `4` بطاقات + `0` مفاتيح `default` | التحقق من بطاقات `AgentCard` ومخططات الأدوات التكرارية وحجب الهويات والأسرار بحدود hex آمنة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — قراءة مخرجات المقارنة المعيارية وتحليل $\alpha_{\text{tok}}$ و$\Delta\text{Acc}$ (10 دقائق)
شغّل [`examples/multi_agent_supervisor.py`](examples/multi_agent_supervisor.py) وتحقّق من:
1. لماذا يوصي التقرير باختيار `single_agent` لمهمة `t1_simple_sla_lookup` رغم تساوي الدقة (`1.00`)، ولماذا ينتقل إلى `multi_agent_structured` في مهمتَي `ZATCA` و`PDPL`.
2. كيف يختلف `HandoffPacket.render_for_recipient()` بين وضع `structured` ووضع `unstructured_prose` وما أثره المباشر على `context_loss_drift`.

### المهمة 2 — تدقيق رسم `LangGraph StateGraph` والتصعيد الحتمي (10 دقائق)
افحص دالة `build_langgraph_coordinator()` وتأكّد من:
1. كيف يربط `add_conditional_edges("evaluator", route_after_evaluator, ...)` بين المسارات الثلاثة (`revise`، `escalate`، `done`).
2. كيف يضمن غياب أي استدعاء `exec()` أو منطق كلمات مفتاحية وهمي، واعتماد جميع القرارات على استجابات `HTTP` حقيقية عبر `httpx` و`respx`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`architecture_promotion_gate_challenge`):
1. اكتب بوابة قرار هندسية تستقبل نتائج مهمة معيارية (`single_result` و`multi_structured_result` و`multi_prose_result`) وتعيد قاموساً يحسب:
   - `alpha_tok` عبر `compute_token_amplification()`
   - `delta_acc` (`multi_structured.accuracy - single.accuracy`)
   - `drift_reduction` (`multi_prose.context_loss_drift - multi_structured.context_loss_drift`)
   - `promote_to_multi_agent`: قيمة منطقية تكون `True` فقط إذا تحقّق `delta_acc >= 0.15` و`alpha_tok <= 3.0` و`multi_structured.context_loss_drift == 0.0`.
2. اختبر البوابة على المهام الثلاث وتأكّد أن مهمة `t1_simple_sla_lookup` تُبقي القرار على الوكيل الواحد، بينما تنجح مهمتا `ZATCA` و`PDPL` في بوابة الترقية.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/multi_agent_supervisor.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_multi_agent_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 12

- [ ] تشغيل المقارنة المعيارية وفهم سبب تفوق الوكيل الواحد في المهام البسيطة.
- [ ] التحقق من انخفاض انجراف فقدان السياق من `> 0.65` في النثر إلى `0.00` في `HandoffPacket` المهيكل.
- [ ] التحقق من تصعيد `t4_unresolvable_escalation` حتمياً عند `max_rounds=3`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_multi_agent_checkpoint.py`](tests/test_multi_agent_checkpoint.py) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ثم الانتقال إلى [**المحطة 12 — الوكلاء طويلو التشغيل والتعافي من الأخطاء**](../12-long-running-agents-and-recovery/README.md).

[العودة إلى صفحة المحطة](README.md)
