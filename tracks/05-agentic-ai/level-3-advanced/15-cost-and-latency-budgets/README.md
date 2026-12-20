[المحطة السابقة: أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد](../14b-mcp-security-oauth-and-supply-chain/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-multi-agent-workflow-tracing-tests/README.md)

# المحطة 15 — ميزانيات التكلفة وزمن الاستجابة (`Cost and Latency Budgets`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/15-cost-and-latency-budgets/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **105 دقيقة** (`25 د` اقتصاديات رموز الاستدلال والتخزين المؤقت للموجه وميزانية الكمون + `35 د` بناء `BudgetGovernor` عبر `tiktoken` وساعة رتيبة قابلة للحقن + `20 د` تحليل عتبة التخفيض الناعم `0.75 -> 0.50` وإحصائيات `p50`/`p95` عبر `numpy` + `25 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد (`14b`)](../14b-mcp-security-oauth-and-supply-chain/README.md) · [تقييم وتتبع مسارات الوكلاء (`13`)](../13-agent-evaluation-and-tracing/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `tiktoken>=0.7`، `numpy>=1.26`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/budget_controller.py`](examples/budget_controller.py) · [`assignment.md`](assignment.md) · [`tests/test_budgets_checkpoint.py`](tests/test_budgets_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الوكلاء الإنتاجية الحديثة لم تعد الفاتورة ولا زمن الاستجابة مجرد دالة خطية في عدد خطوات الوكيل (`max_steps`). قد تستهلك أربع خطوات فقط بنموذج استدلالي مرتفع الكلفة (`frontier` مع `reasoning_effort="high"`) آلاف **رموز التفكير (`reasoning_tokens`)** مع إعادة إرسال بادئة نظام ضخمة دون **تخزين مؤقت للموجه (`Prompt Caching`)**، فتتجاوز الفاتورة سقف التشغيل ويفشل اتفاق مستوى الخدمة (`SLA`) لزمن أول رمز (`TTFT`) أو الزمن الكلي (`End-to-End Latency`).

تنهار ثلاث ممارسات بدائية فور الانتقال إلى حركة مرور حقيقية:

1. **تسعير موحّد لجميع الرموز:** دمج المدخلات غير المخزّنة مع المدخلات المخزّنة مؤقتاً (التي تحظى بخصم `50%–90%`) ومع رموز الاستدلال والمخرجات يُنتج تقديرات تكلفة مشوّهة تخدع لوحات `FinOps`.
2. **تجاهل زمن أول رمز (`TTFT`) مقابل الزمن الكلي (`e2e`):** قد يبقى إجمالي الخطوات منخفضاً بينما يتجمد البث الأولي لأكثر من `700ms` فيُغلق العميل الاتصال أو يكرر الطلب فتتضاعف التكلفة.
3. **إسقاط التشغيل فجأةً دون تخفيض تدريجي (`Graceful Degradation`):** الانتقال مباشرة من النموذج الأقوى إلى الفشل التام عند `100%` من الميزانية يهدر الفرص التي يكفي فيها تخفيض فئة النموذج وجهد الاستدلال (`frontier/high -> fast/low`) عند عتبة ناعمة (`0.75` أو خفضها إلى `0.50` لتوفير مبكر أكبر).

الحل الإنتاجي المعتمد في [`examples/budget_controller.py`](examples/budget_controller.py) يبني **حاكم الميزانية والكمون (`BudgetGovernor`)**:

1. **محاسبة دقيقة بأربعة أوعية عبر `tiktoken` (`o200k_base` مع بديل حتمي في البيئات المعزولة):** فصل `uncached_input_tokens` و`cached_input_tokens` (بخصم `75%` على `frontier` و`50%` على `fast`) و`reasoning_tokens` و`output_tokens` لحساب التكلفة الفعلية والوفورات المتحققة من التخزين المؤقت بدقة.
2. **قياس كمون `TTFT` والزمن الكلي بساعة رتيبة قابلة للحقن (`clock: Callable[[], float] = time.monotonic`):** تسجيل الفارق الزمني الحقيقي دون أي انتظار مصطنع (`time.sleep`)، مع حساب توزيعات الأسطول `p50` و`p95` عبر `numpy.percentile`.
3. **تحكّم ثنائي المرحلة (`Soft Downgrade` + `Hard Circuit-Breaker`):** تخفيض تلقائي من `frontier / high` إلى `fast / low` فور بلوغ أعلى نسبة استهلاك عتبة `soft_downgrade_ratio` (فخفض العتبة من `0.75` إلى `0.50` يُبكّر التخفيض ويرفع نسبة التوفير)، ثم قاطع دائرة صلب قبل الخطوة المكلّفة يعيد حالة مهيكلة دقيقة (`HARD_COST_CAP_EXCEEDED` أو `LATENCY_SLA_EXCEEDED` أو `TTFT_SLA_EXCEEDED` أو `TOKEN_CAP_EXCEEDED` أو `STEP_CAP_EXCEEDED`) مع حفظ المنجز الجزئي.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد الحوكمة | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **توجيه النماذج وجهد الاستدلال** | **التخفيض المتدرج (`frontier/high -> fast/low`)** عند `soft_downgrade_ratio` (افتراضي `0.75`، أو `0.50` لحزم الأعمال الحساسة للتكلفة) | نموذج موجّه مسبقاً (`Router Classifier`) قبل الخطوة الأولى للمهام البسيطة جداً | تشغيل كل خطوات الصياغة والتلخيص بنموذج `frontier` وجهد استدلال عالٍ |
| **التخزين المؤقت للموجه (`Prompt Caching`)** | تثبيت البادئة الساكنة (تعليمات النظام ومخططات الأدوات) في بداية السياق لرفع نسبة `cached_input_tokens` بخصم `50%–90%` | اختصار السياق بالتلخيص الدلالي عند تغيّر المستندات في كل طلب | إدراج طابع زمني أو معرّف عشوائي في أول سطر من موجه النظام فينهار التخزين المؤقت |
| **حماية اتفاق مستوى الخدمة (`SLA`)** | فحص قاطع الدائرة قبل الخطوة (`pre-step`) + فحص `TTFT` والزمن الكلي بعد الخطوة + مراقبة `p95` عبر `numpy.percentile` | تنفيذ متوازٍ مع إلغاء سباقي (`Hedged Requests`) لتطبيقات الصوت الفورية | الاعتماد على متوسط الكمون (`mean`) وحده أو عدّ الخطوات دون قياس الكلفة والزمن |
| **محاسبة الرموز (`Token Accounting`)** | `tiktoken` (`o200k_base`) قبل الإرسال + مطابقة فواتير المزوّد الفعلية لرموز الاستدلال والتخزين المؤقت | قراءة حقول `usage` من استجابة المزوّد في الإنتاج مع `tiktoken` للتقدير المسبق | تقدير الرموز بعدد الكلمات أو الأحرف الساذج الذي يخطئ بشدة مع النصوص العربية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض التخفيض التلقائي للنموذج (`frontier -> fast`) داخل مسارات عالية الخطورة تتطلب دقة استدلالية قصوى في كل خطوة ولا تقبل هبوط الجودة مقابل الكلفة (مثل المراجعة التنظيمية أو الجراحة البرمجية الحرجة على الإنتاج)؛ في تلك الحالات أبقِ فئة النموذج ثابتة، واكتفِ بقاطع دائرة صلب للتكلفة والزمن مع تصعيد بشري عند الاقتراب من السقف.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    IN["Next Agent Step Spec"] --> U["Compute Peak Utilization Ratio<br/>max(cost, tokens, e2e_ms, steps)"]
    U --> SOFT{"peak_ratio >= soft_downgrade_ratio?<br/>(default 0.75 · aggressive 0.50)"}
    SOFT -- "نعم" --> FAST["Downgrade Tier<br/>frontier/high -> fast/low"]
    SOFT -- "لا" --> FRONT["Keep Tier<br/>frontier/high"]
    FAST & FRONT --> PRE{"Pre-Step Hard Circuit-Breaker<br/>Projected Cost / Tokens / e2e / Steps"}
    PRE -- "Exceeds Cap" --> STOP["Graceful Hard Stop<br/>(HARD_COST_CAP / LATENCY_SLA / ...)"]
    PRE -- "Within Caps" --> RUN["Execute Step + Count tiktoken<br/>(Uncached / Cached / Reasoning / Output)"]
    RUN --> TTFT{"Observed TTFT > max_step_ttft_ms?"}
    TTFT -- "نعم" --> TSTOP["Circuit-Break: TTFT_SLA_EXCEEDED"]
    TTFT -- "لا" --> NEXT["Commit StepUsage + Update Fleet p50/p95"]
```

### معادلات التكلفة الدقيقة والعتبة الناعمة وقاطع الدائرة

1. **معادلة تكلفة الخطوة بخصم التخزين المؤقت ورموز الاستدلال:**
   مع نسبة خصم التخزين المؤقت $\delta \in [0.50, 0.90]$ لكل فئة نموذج $m \in \{\text{frontier}, \text{fast}\}$، تُحسب تكلفة الخطوة $i$ والوفر المباشر من التخزين المؤقت كما يلي:

$$C_i(m) = \frac{n_{\text{in}}\cdot r_{\text{in}}^{(m)} + n_{\text{cache}}\cdot (1-\delta_m)r_{\text{in}}^{(m)} + n_{\text{reason}}\cdot r_{\text{reason}}^{(m)} + n_{\text{out}}\cdot r_{\text{out}}^{(m)}}{10^6}$$

$$\text{CacheSavings}_i(m) = \frac{n_{\text{cache}}\cdot \delta_m \cdot r_{\text{in}}^{(m)}}{10^6}$$

2. **معادلة نسبة الاستهلاك القصوى وعتبة التخفيض الناعم:**
   يُقاس الضغط الموحّد عبر الأبعاد الأربعة قبل كل خطوة باستخدام الساعة الرتيبة:

$$\rho(t) = \max\!\left(\frac{C_{\text{used}}}{C_{\max}},\; \frac{N_{\text{used}}}{N_{\max}},\; \frac{\max(L_{\text{used}}, L_{\text{clock}}(t))}{L_{\max}},\; \frac{k_{\text{used}}}{k_{\max}}\right)$$

   ويُفعَّل التخفيض إلى `fast/low` متى تحقق $\rho(t) \ge \alpha_{\text{soft}}$. لذلك فإن **خفض** $\alpha_{\text{soft}}$ من $0.75$ إلى $0.50$ يحقق الشرط عند خطوة أبكر، فيقلّص عدد خطوات `frontier/high` ويرفع نسبة التوفير الكلي مع الحفاظ على إتمام المهمة.

3. **ضبط ذيل الكمون للأسطول (`p50` / `p95` SLA):**
   يُقاس التزام الأسطول بحدود الكمون عبر الشريحتين $P_{50}$ و$P_{95}$ لزمن أول رمز $\text{TTFT}$ والزمن الكلي $L_{\text{e2e}}$ عبر `numpy.percentile` لضمان عدم اختفاء ذيول التأخير خلف المتوسط الحسابي.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في القياسات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار نسبة إصابة التخزين المؤقت (`0% Cache Hit`)** | ارتفاع تكلفة المدخلات `4x` رغم ثبات تعليمات النظام | حقن `timestamp` أو `request_id` في بداية البادئة الساكنة | فصل `static_prefix_prompt` الثابت تماماً عن `dynamic_user_prompt` المتغير في نهاية السياق |
| **2. تضخم فاتورة رموز الاستدلال الخفية (`Reasoning Bloat`)** | الفاتورة أعلى `3x` من توقعات `output_tokens` | احتساب `output_tokens` وحدها وإغفال `reasoning_tokens` ذات الكلفة العالية | فصل `reasoning_tokens` في `StepUsage` وتخفيض `reasoning_effort` من `high` إلى `low` عند العتبة الناعمة |
| **3. خلط اتجاه عتبة `soft_downgrade_ratio` عند الضبط** | رفع العتبة من `0.75` إلى `0.90` يقلّل التوفير بدل زيادته | التباس مفهومي بين خفض العتبة (تخفيض أبكر = توفير أعلى) ورفعها | توثيق واختبار قاعدة `0.75 -> 0.50` حتمياً في `pytest` لمقارنة التوفير أمام خط أساس `frontier` |
| **4. تجاوز سقف الإنفاق بسبب التحقق البعدي فقط** | خطوة واحدة ثقيلة تتخطى `max_cost_usd` بنسبة `40%` | فحص الميزانية بعد تنفيذ الخطوة بدلاً من التقدير قبلها | تنفيذ `check_pre_step_circuit_breaker()` قبل الإرسال بتقدير `tiktoken` والتوقف فورياً عند التجاوز |
| **5. إخفاء بطء البث الأولي خلف متوسط الزمن الكلي** | شكاوى مستخدمين من تجمّد الواجهة رغم بقاء `e2e` مقبولاً | عدم فرض سقف مستقل لزمن `TTFT` وعدم مراقبة `p95` | فرض `max_step_ttft_ms` كقاطع دائرة فوري (`TTFT_SLA_EXCEEDED`) وحساب `ttft_p95_ms` عبر `numpy.percentile` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/budget_controller.py`](examples/budget_controller.py) ثلاث تجارب حتمية بساعة رتيبة قابلة للحقن: مقارنة التخفيض عند `0.75` مقابل خفضه إلى `0.50` أمام خط أساس `frontier` الخالص، ثم إيقاف حلقة مكونة من `12` خطوة عبر قاطع الدائرة الصلب وحساب `p50`/`p95` عبر `numpy.percentile`.

```bash
# تشغيل حاكم الميزانية والكمون ومقارنة الوفورات وإحصائيات SLA
PYTHONDONTWRITEBYTECODE=1 python3 examples/budget_controller.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_budgets_checkpoint.py
```

### توزيع الوقت المقترح (105 دقيقة)

1. **اقتصاديات الرموز والتخزين المؤقت والاستدلال (25 دقيقة):** فهم معادلة الأوعية الأربعة وأثر خصم `50%–90%` وجهد الاستدلال.
2. **التطبيق التفاعلي لحاكم `BudgetGovernor` في Colab (35 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص القياسات الحقيقية عبر `tiktoken` والساعة الرتيبة القابلة للحقن.
3. **تحليل حساسية `soft_downgrade_ratio` و`p50`/`p95` (20 دقيقة):** مقارنة `0.75` مقابل `0.50` ورصد قواطع الدائرة الخمسة (`HARD_COST_CAP` و`LATENCY_SLA` و`TTFT_SLA`).
4. **واجب إثبات البناء (25 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [OpenAI Platform — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — إدارة زمن الاستجابة وحدود الرموز والتحكم بالتكلفة في الأنظمة الإنتاجية.
- [OpenAI Platform — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — هيكلة البادئات الساكنة للاستفادة من خصومات التخزين المؤقت وخفض `TTFT`.
- [Claude Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — مبادئ تثبيت السياق المشترك وتخفيض كلفة المدخلات المتكررة حتى `90%`.
- [OpenAI `tiktoken` — Fast BPE Tokenizer](https://github.com/openai/tiktoken) — المكتبة القياسية لعدّ الرموز بدقة عبر ترميز `o200k_base` قبل الاستدعاء.
- [OpenTelemetry — GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) — حقول القياس المعيارية لاستهلاك الرموز والتكلفة والكمون.
- [FinOps Foundation — Cloud & AI Cost Management](https://www.finops.org/) — مبادئ حوكمة الإنفاق السحابي وقياس كفاءة التشغيل.

### شروحات مرئية منتقاة (YouTube)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — فهم العوامل المعمارية لاستهلاك الرموز وزمن التوليد في الحلقات المتكررة.
- [freeCodeCamp.org — Production RAG with Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — ضبط الميزانيات وزمن الاستجابة ومنع الحلقات المكلفة في خطوط العمل الحية.

[المحطة السابقة: أمن خوادم MCP وتفويض OAuth 2.1 وسلسلة التوريد](../14b-mcp-security-oauth-and-supply-chain/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-multi-agent-workflow-tracing-tests/README.md)
