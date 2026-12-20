# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | حالات اختبار الوكلاء (`Agent Test Cases`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تطبيق والتحقق من أوضاع مطابقة مسار الأدوات الثلاثة (`exact` و**`ordered_subset`** و`unordered_allowlist`)، ومحققات عقود المعاملات (`order_id` و`idempotency_key`)، وشروط الحالة النهائية والأثر الجانبي (`StatePostCondition`)، وسقف الخطوات (`max_steps`)، وحساب منحنى الموثوقية $\text{pass@}k$ مقابل $\text{pass}^k$.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_agent_eval_checkpoint.py`](tests/test_agent_eval_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **وضع `exact`** | تطابق تام | نجاح `order_lookup_exact` ورفض المسار الذي يضيف أداة استكشافية غير متوقعة |
| **وضع `ordered_subset` (`Subset Ordered`)** | تتابع جزئي مرتب | السماح بقراءة بريئة مسبقة (`get_order` قبل `search_kb` ثم `create_ticket`) مع رفض الترتيب المعكوس |
| **وضع `unordered_allowlist`** | مجموعة غير مرتبة + قائمة سماح | السماح بتبديل ترتيب أدوات القراءة المطلوبة مع رفض أي أداة خارج قائمة السماح |
| **شروط الأثر الجانبي (`StatePostCondition`)** | كشف الهلوسة | رفض سيناريو `bad_hallucinated_ticket_no_side_effect` الذي يدّعي إنشاء تذكرة دون تعديل `SimulatedOpsState` |
| **عقود المعاملات وحد الخطوات** | `idempotency_key` + `order_id` + `max_steps` | رفض غياب `idempotency_key`، ورفض `order_id` الفارغ، ورفض تجاوز `max_steps` والأداة المحظورة `delete_ticket` |
| **منحنى `pass@k` مقابل `pass^k`** | دقة رياضية (`math.comb` + `numpy`) | تحقق `compute_pass_pow_k_bernoulli(0.8, 5) == 0.32768` وتزايد `pass@k` وتناقص `pass^k` مع زيادة `k` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مقارنة أوضاع المسار الثلاثة ووضع `ordered_subset` (10 دقائق)
افحص `check_trajectory_match()` في [`examples/agent_test_suite.py`](examples/agent_test_suite.py) وتأكد من:
1. كيف يقبل وضع **`ordered_subset`** المسار `["get_order", "search_kb", "create_ticket"]` للمتطلب `("search_kb", "create_ticket")` بينما يرفضه وضع `exact`، وكيف يرفض `ordered_subset` الترتيب المعكوس `["create_ticket", "search_kb"]`.
2. كيف يقبل وضع **`unordered_allowlist`** تنفيذ `search_kb` و`get_order` بأي ترتيب بينما يحجب فوراً أي أداة خارج `allowed_tools`.

### المهمة 2 — التحقق من الأثر الجانبي وعقود المعاملات وحد الخطوات (10 دقائق)
شغّل [`examples/agent_test_suite.py`](examples/agent_test_suite.py) وراجع:
1. كيف يكشف `StatePostCondition` السيناريو السلبي `bad_hallucinated_ticket_no_side_effect` رغم وجود عبارة `Ticket TCK-999 created` في النص النهائي.
2. كيف يلتقط `evaluate_scenario()` كلاً من `idempotency_key` الفارغ، و`order_id` الفارغ عبر `ArgPredicate`، وتجاوز `max_steps` في `bad_step_budget` (`4 > 3`)، والأداة المحظورة `delete_ticket`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`ordered_subset_and_reliability_challenge`):
1. ابنِ سيناريو `AgentEvalScenario` بوضع **`match_mode="ordered_subset"`** يتحقق من التسلسل `("search_kb", "create_ticket")` مع حظر `delete_ticket` وسقف `max_steps=4` وشرط `ArgPredicate` يمنع `order_id` الفارغ وشرط `StatePostCondition` يؤكد وجود تذكرة `SEV2` فعلية.
2. اختبر فشل سيناريو حد الخطوات (`bad_step_budget` مع `max_steps=3`) وتأكد من ظهور رسالة `Step budget exceeded`.
3. احسب عبر `compute_reliability_curve()` القيمة الفردية $\hat{p}$ المطلوبة حتى يبقى $\text{pass}^5_{\text{Bernoulli}} \ge 0.80$ (تلميح: $0.80^{1/5} \approx 0.9564$).

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_test_suite.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_agent_eval_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى المتوسط

- [ ] التحقق من سلوك `exact` و`ordered_subset` و`unordered_allowlist` على المسارات المسجلة عبر `respx`.
- [ ] التحقق من كشف `order_id` الفارغ و`idempotency_key` المفقود وتجاوز `max_steps` وهلوسة الأثر الجانبي.
- [ ] اجتياز جميع `13` اختباراً في [`tests/test_agent_eval_checkpoint.py`](tests/test_agent_eval_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ثم الانتقال إلى [**مشروع المستوى المتوسط — وكيل يدعم MCP مع خطوة موافقة بشرية**](../project-mcp-enabled-agent-approval/README.md).

[العودة إلى صفحة المحطة](README.md)
