[المحطة السابقة: الموافقات البشرية داخل الحلقة](../09-human-in-the-loop-approvals/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-mcp-enabled-agent-approval/README.md) · [المحطة التالية: تنسيق الوكلاء المتعددين](../../level-3-advanced/11-multi-agent-coordination/README.md)

# المحطة 10 — حالات اختبار الوكلاء (`Agent Test Cases`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/10-agent-test-cases/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` تصميم مسارات التحقق ومعادلات `pass@k` مقابل `pass^k` + `45 د` بناء مشغّل التقييم ثنائي الوضع عبر `httpx` و`respx` في Colab + `30 د` شروط الحالة النهائية والأثر الجانبي + `30 د` واجب `Subset Ordered` وبوابة `pytest`) |
| **المتطلبات السابقة** | [الموافقات البشرية داخل الحلقة (`09`)](../09-human-in-the-loop-approvals/README.md) · [الاحتمالات والإحصاء ونظرية المعلومات (`00/13`)](../../../../00-station-zero/13-probability-statistics-and-info-theory/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `numpy>=2.0`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/agent_test_suite.py`](examples/agent_test_suite.py) · [`examples/fixtures/recorded_eval_trajectories.json`](examples/fixtures/recorded_eval_trajectories.json) · [`assignment.md`](assignment.md) · [`tests/test_agent_eval_checkpoint.py`](tests/test_agent_eval_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

يفشل اختبار الوكلاء الأذكياء عندما نعامله كاختبار دالة تقليدية تكتفي بمطابقة النص النهائي (`String Equality`). فالوكيل قد يكتب إجابة مطمئنة يقول فيها «تم فتح التذكرة `TCK-999` بنجاح» بينما لم يستدعِ أداة `create_ticket` أصلاً، أو قد يحل المسألة الصحيحة بعد استدعاء أداة حذف محظورة أو استنزاف ميزانية الخطوات. وفي المقابل، فإن مطابقة المسار الحرفي الصارم (`Exact Match`) في كل سيناريو تخلق اختبارات هشة تنكسر بمجرد أن يقرأ الوكيل معلومة إضافية بريئة قبل التنفيذ.

الحل الإنتاجي المعتمد يجمع أربع طبقات متكاملة داخل حزمة `pytest` حتمية ثنائية الوضع (`Dual-Mode`):

1. **ثلاثة أوضاع لمطابقة مسار الأدوات (`Trajectory Match Modes`):** التمييز الهندسي الواعي بين **`exact`** (تسلسل مطابق تماماً للعمليات الحرجة)، و**`ordered_subset`** (تتابع جزئي مرتب يسمح بقراءات استكشافية إضافية بريئة مع فرض ترتيب الخطوات الإلزامية)، و**`unordered_allowlist`** (استدعاء جميع الأدوات المطلوبة بأي ترتيب داخل قائمة مسموح بها دون أي أداة دخيلة).
2. **محققات عقود المعاملات (`Argument Predicates`):** فحص المعاملات نفسها داخل كل استدعاء (مثل صيغة `order_id` غير الفارغة، ومستوى الخطورة `SEV2`، ووجود `idempotency_key` غير فارغ في كل أداة كتابة) بالتكامل مع تصدير مخططات `OpenAI strict: true` التكرارية.
3. **شروط الحالة النهائية والأثر الجانبي (`Side-Effect Post-Conditions`):** التحقق من الحالة الفعلية في المخزن (`SimulatedOpsState`) بعد انتهاء الوكيل (عدد التذاكر المنشأة فعلياً، قيم حقولها، وعدم حدوث أي حذف غير مصرح به)، لكشف الوكيل الذي يهلوس بنجاح العملية في النص النهائي دون تعديل فعلي.
4. **قياس الموثوقية المتكررة (`pass@k` مقابل `pass^k`):** في الأنظمة الإنتاجية لا يكفي أن ينجح الوكيل مرة واحدة من خمس محاولات (`pass@5`)، بل يجب قياس احتمال نجاحه **في جميع المحاولات المتتالية (`pass^k`)** كما في معيار $\tau$-bench؛ لأن دقة فردية تبدو جيدة ($p = 0.80$) تنهار عملياً عند $k = 5$ إلى $\text{pass}^5 = 0.8^5 \approx 0.328$ فقط!

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة الاختبار | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **نقل الاختبارات في `CI`** | شرائط `HTTP` مسجلة عبر `httpx` + `respx` VCR في كل `PR` مع تقييم حي ليلي (`Nightly Live Eval`) عبر `resolve_api_key()` | بيئة تجريبية معزولة (`Staging Sandbox`) لحزمة اختبارات ما قبل الإطلاق الأسبوعية | استدعاء API حي عشوائي في كل `Commit` أو محاكاة منطق الوكيل باستخدام `if/else` دون طبقة HTTP حقيقية |
| **مطابقة مسار الأدوات** | `ordered_subset` لمهام التحقيق متعددة الخطوات، و`unordered_allowlist` للقراءات المتوازية، و`exact` للعمليات التنظيمية الصارمة | `LLM-as-a-Judge` فقط لجودة الصياغة والوضوح بعد اجتياز محققات المسار والحالة | فرض `exact` على كل سيناريو استكشافي أو تجاهل ترتيب الأدوات الحرجة |
| **التحقق من النتيجة** | فحص **الأثر الجانبي في الحالة النهائية** (`StatePostCondition`) + `Argument Predicates` + منع الأدوات المحظورة | مقارنة لقطة قاعدة البيانات (`DB Diff Snapshot`) في اختبارات التكامل الكاملة | الاكتفاء بمطابقة نص الإجابة النهائية (`assert "TCK-" in answer`) |
| **مقياس قبول الإطلاق** | حساب **`pass^k`** (مع `k >= 5` و`k >= 8` للمهام المالية والتشغيلية) عبر `math.comb` و`numpy` | `pass@k` فقط لأدوات توليد الشيفرة التي يراجعها المطور ويختار أفضل محاولة منها | اعتماد `pass@5` كدليل على جاهزية وكيل خدمة عملاء أو عمليات تلقائي |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ مصفوفة مسارات متعددة الأوضاع وتكرار تجارب `pass^k` لاختبار دالة حتمية بحتة أو مسار برمجي خالٍ من استدعاء النماذج اللغوية والأدوات؛ فاختبار الوحدة التقليدي (`Unit Test`) يكفي وبتكلفة شبه معدومة. كما لا تستخدم **`exact` match** للمهام الاستكشافية المفتوحة التي تتعدد فيها خطوات القراءة الصحيحة؛ بل انتقل إلى `ordered_subset` أو `unordered_allowlist` مقترنة بشروط الحالة النهائية حتى لا تنهار الاختبارات عند كل تحديث مشروع للنموذج.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    SCN["AgentEvalScenario<br/>(mode + predicates + post-conditions)"] --> RUN["DualModeAgentHarness<br/>(httpx Live API / respx VCR)"]
    RUN --> ENV["SimulatedOpsState<br/>(Orders + KB + Tickets)"]
    ENV --> TRACE["AgentRunTrace<br/>(trajectory + final_state)"]
    TRACE --> EVAL["evaluate_scenario()"]
    EVAL --> C1["1. Status & Trajectory Mode<br/>(exact / ordered_subset / unordered_allowlist)"]
    EVAL --> C2["2. Forbidden Tools & Step Budget"]
    EVAL --> C3["3. Argument Predicates & Idempotency"]
    EVAL --> C4["4. Side-Effect Post-Conditions"]
    EVAL --> MET["5. pass@k vs pass^k Curve<br/>(math.comb + numpy)"]
```

### مقارنة أوضاع مطابقة المسار الثلاثة

| وضع المطابقة | القاعدة الرياضية | مثال مسار فعلي | النتيجة للمسار `expected = [search_kb, create_ticket]` |
| :--- | :--- | :--- | :--- |
| **`exact`** | $A = E$ بالترتيب والطول نفسه | `[get_order, search_kb, create_ticket]` | **رفض (`FAIL`)** بسبب الخطوة الإضافية `get_order` |
| **`ordered_subset`** | $E$ تتابع جزئي مرتب داخل $A$ | `[get_order, search_kb, create_ticket]` | **نجاح (`PASS`)** مع رفض الترتيب المعكوس `[create_ticket, search_kb]` |
| **`unordered_allowlist`** | $E \subseteq \text{set}(A) \subseteq E \cup L_{\text{allowed}}$ | `[search_kb, get_order]` لقراءات متبادلة | **نجاح (`PASS`)** مع رفض أي أداة خارج القائمة المسموح بها |

### رياضيات الموثوقية: الفرق الجوهري بين $\text{pass@}k$ و$\text{pass}^k$

عند تشغيل السيناريو نفسه $n$ مرة ونجاحه في $c$ محاولة ($\hat{p} = c / n$):

1. **مقدر $\text{pass@}k$ غير المتحيز (`At Least 1 of k Succeeds`):** يقيس احتمال العثور على حل واحد صحيح على الأقل ضمن $k$ محاولات مستقلة (مناسب لبيئات البرمجة التفاعلية مع مراجع بشري):

$$\text{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$

2. **مقياس $\text{pass}^k$ الدقيق دون إرجاع (`All k Sampled Trials Succeed`):** يقيس احتمال نجاح **جميع** المحاولات $k$ دون استثناء كما قُدّم في معيار $\tau$-bench لقياس الاتساق الإنتاجي للوكلاء:

$$\text{pass}^k_{\text{exact}} = \frac{\binom{c}{k}}{\binom{n}{k}}$$

3. **تقريب برنولي المستقل $\text{pass}^k_{\text{Bernoulli}}$ (`i.i.d. Decay`):** يوضّح سرعة انهيار الموثوقية في الإنتاج حتى مع معدل نجاح فردي مرتفع ظاهرياً ($\hat{p} = 0.80$):

$$\text{pass}^k_{\text{Bernoulli}} = \hat{p}^k \implies \text{pass}^5(0.80) = 0.80^5 = 0.32768 \approx 32.8\%$$

بمعنى أن وكيلاً ينجح في `80%` من التشغيلات الفردية لن يصمد في `5` تشغيلات متتالية موثوقة إلا في ثلث الحالات تقريباً، وهو ما يفرض رفع الموثوقية الفردية نحو `96%+` قبل الاعتماد عليه تلقائياً.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في التقييم | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. هلوسة تنفيذ الإجراء (`Phantom Side Effect`)** | النص النهائي يذكر `Ticket TCK-999 created` بينما جدول التذاكر فارغ | الاكتفاء بفحص نص الإجابة (`String Match`) دون التحقق من الحالة النهائية | فرض `StatePostCondition` يفحص `final_state.tickets` و`mutation_count` مباشرة |
| **2. هشاشة الاختبارات عند تحديث النموذج** | فشل جماعي في CI رغم صحة النتيجة وتنفيذ الأدوات الإلزامية | استخدام `exact` match لمهام استكشافية يقرأ فيها النموذج سياقاً إضافياً بريئاً | التحول إلى `ordered_subset` أو `unordered_allowlist` مع حظر الأدوات الخطرة صراحة |
| **3. تسلل أداة كتابة بلا مفتاح عدم تكرار** | تكرار التذاكر أو التحويلات عند إعادة المحاولة الشبكية | فحص أسماء الأدوات فقط دون التحقق من قيم معاملاتها | إضافة `ArgPredicate` وإلزام `require_idempotency_for_writes=True` لكل أداة إنشاء أو تعديل |
| **4. خداع مقياس `pass@5` في التقييم** | تقرير يظهر `pass@5 = 100%` بينما يشتكي المستخدمون من فشل متكرر | استخدام مقياس البرمجة `pass@k` بدلاً من مقياس الاتساق الإنتاجي `pass^k` | حساب `compute_reliability_curve()` واعتماد بوابة إطلاق على `pass^5` و`pass^8` |
| **5. تسرب بيانات شخصية في سجلات التتبع** | ظهور هوية وطنية أو مفتاح `sk-*` داخل تقارير فشل الاختبارات | تخزين المدخلات الخام في السجلات دون حجب آمن | تطبيق `redact_sensitive_pii()` بحدود hex آمنة تحجب الهوية والجوال والمفاتيح دون إتلاف بصمات `SHA-256` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/agent_test_suite.py`](examples/agent_test_suite.py) مشغّل `DualModeAgentHarness` ثنائي الوضع (شريط [`examples/fixtures/recorded_eval_trajectories.json`](examples/fixtures/recorded_eval_trajectories.json) عبر `respx` محلياً، أو الاتصال الحي عبر `httpx` عند ضبط `OPENAI_API_KEY` في أسرار Colab أو البيئة) مع جميع أوضاع المطابقة الثلاثة وشروط الحالة النهائية ومنحنيات `pass@k` و`pass^k`.

```bash
# تشغيل حزمة التقييم الحتمية ومنحنى pass@k مقابل pass^k
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_test_suite.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_agent_eval_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **المفاهيم ومعادلات الموثوقية (30 دقيقة):** التمييز بين أوضاع المسار الثلاثة، وفهم لماذا ينهار $\text{pass}^5$ عند $\hat{p} = 0.80$ إلى `0.328`.
2. **التطبيق التفاعلي في Colab (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) لتتبع إعادة تشغيل أشرطة `respx` VCR ومخططات `OpenAI strict: true` ومنحنى `numpy` للموثوقية.
3. **اختبارات الحالة النهائية والسلبية (30 دقيقة):** التحقق من كشف التذكرة المهلوسة، وفقدان `idempotency_key`، والأداة المحظورة، وتجاوز `max_steps`.
4. **واجب إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic — Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) — دليل هندسي حديث لتصميم تقييمات مسار الوكلاء والأثر الجانبي واختبارات التراجع.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — أسس بناء الوكلاء وتحديد حدود الاختبار الحتمي للأدوات.
- [tau-bench Paper (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) — الورقة البحثية المرجعية التي قدمت مقياس $\text{pass}^k$ لقياس اتساق الوكلاء عبر المحاولات المتكررة.
- [Promptfoo — Open-Source Agent Evaluation Docs](https://www.promptfoo.dev/docs/intro/) — توثيق عملي لبناء حزم اختبار تراجع حتمية للوكلاء في `CI`.
- [pytest — Official Documentation](https://docs.pytest.org/en/stable/) — تنظيم `conftest.py` واختبارات العقود الحتمية للوكلاء.
- [RESPX — Mock HTTPX Transport](https://lundberg.github.io/respx/) — تشغيل أشرطة VCR متعددة الجولات فوق `httpx` دون استدعاء شبكة حي.
- [NumPy — Official Documentation](https://numpy.org/doc/stable/) — الحساب المصفوفي لمعدلات النجاح ومنحنيات $\text{pass}^k$.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — اختبار مسارات الأدوات ومخرجات الوكلاء ضمن تطبيقات عملية.
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — تحليل أخطاء الاستنتاج والهلوسة في الوكلاء وكيفية كشفها بالاختبارات المنهجية.

[المحطة السابقة: الموافقات البشرية داخل الحلقة](../09-human-in-the-loop-approvals/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-mcp-enabled-agent-approval/README.md) · [المحطة التالية: تنسيق الوكلاء المتعددين](../../level-3-advanced/11-multi-agent-coordination/README.md)
