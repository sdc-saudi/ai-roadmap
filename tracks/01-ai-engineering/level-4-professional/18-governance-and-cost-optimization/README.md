[المحطة السابقة: الاعتمادية واختبارات التحمل](../17-reliability-and-load-testing/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التقييم الإنتاجي والاستجابة للحوادث](../19-production-evaluation-and-incident-response/README.md)

# الحوكمة وتحسين التكلفة (`Governance & Cost Optimization — AI FinOps`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المحترف (`Professional`) |
| **الصيغة التعليمية** | ورقة عمل ودراسة حالة هندسية (`Case Study Worksheet` — بدون `notebook.ipynb`) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` معادلات `TCO` ورموز التفكير والبنية الداعمة + `30 د` تشغيل حاسبة `FinOps` وتحليل الحساسية + `35 د` استكمال مصفوفة `SDAIA / PDPL` و`NIST AI RMF` في `worksheet.md` + `15 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | الاعتمادية واختبارات التحمل (`17`) |
| **الحزم الفعلية** | `pydantic`، `tiktoken`، `numpy`، `pytest` |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/finops_cost_model.py`](examples/finops_cost_model.py) · [`assignment.md`](assignment.md) · [`tests/test_finops_governance_checkpoint.py`](tests/test_finops_governance_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الذكاء الاصطناعي الإنتاجية الحديثة، لا تتوقف الفاتورة عند سعر رموز الإدخال والإخراج المرئي فقط؛ فإطلاق نموذج تفكير (`Reasoning Model`) على كل استعلام بسيط يضاعف رموز الإخراج المخفية (`1.5x` إلى `3.0x`) بصمت، كما أن إهمال تكلفة قاعدة المتجهات والتضمين ومُعيد الترتيب (`Reranker`) يخلق فجوة مالية خطيرة عندما ينخفض إنفاق النماذج اللغوية وتصبح البنية التحتية الجزء الأكبر من التكلفة الكلية (`Total Cost of Ownership — TCO`). وفي المقابل، فإن خفض التكلفة دون ضوابط حوكمة (`SDAIA / PDPL` و`NIST AI RMF`) أو قواطع إنفاق حقيقية لكل مستأجر يفتح الباب إما لاستنزاف الميزانية الشهرية خلال ساعات بسبب حلقة إعادة محاولة معيبة، أو لتسريب بيانات شخصية عبر سجلات المراقبة والنقل العابر للحدود.

تجمع هذه المحطة بين **محرك نمذجة `AI FinOps` برمجي متكامل** و**ورقة عمل حوكمة مؤسسية غير محلولة** عبر أربع ركائز:
1. **حاسبة التكلفة الكلية (`AI Systems TCO`):** تحسب بدقة أثر **التخزين المخبّأ للموجّه (`Prompt Caching`: معامل الكتابة + خصم القراءة المخبّأة)**، و**توجيه المهام غير المتزامنة إلى `Batch API` (`50%` خصم)**، و**مضاعف رموز التفكير (`reasoning_effort`: `none / low / medium / high`)**، إلى جانب **تكلفة البنية التحتية (`Vector DB + Embeddings + Reranker`)** وتوجيه النماذج (`Model Routing`).
2. **قياس خصوبة الرموز العربية وتوزيع الذيل (`tiktoken` + `NumPy`):** يقيس نسبة تضخم الرموز العربية إلى الإنجليزية عبر `o200k_base` (مع بديل حتمي في البيئات المعزولة)، ويحسب مئينيات ذيل الاستهلاك (`p50 / p95 / p99`) وشبكة حساسية التوسع (`50k` -> `150k` -> `250k` طلب).
3. **قواطع دائرة الميزانية لكل مستأجر (`Tenant Spend-Cap Circuit-Breakers`):** تفرض تدرّجاً حتمياً من أربع حالات (`OK` -> `SOFT_ALERT @ 80%` -> `DEGRADE_TO_FAST_MODEL @ 90%` -> `HARD_CAP_BLOCK @ 100%`) مع تقرير تدقيق `JSON` موثّق ببصمة `SHA-256`.
4. **حزمة الحوكمة السعودية والدولية ([`worksheet.md`](worksheet.md)):** تطبيق عملي مباشر لضوابط نظام حماية البيانات الشخصية السعودي (**`SDAIA / PDPL`**) وإطار المخاطر القياسي (**`NIST AI RMF 1.0`: `Govern` / `Map` / `Measure` / `Manage`**) دون حلول جاهزة مسبقاً.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **خفض تكلفة السياق المتكرر** | **تفعيل `Prompt Caching`** على البادئة الثابتة (`System Prompt + Policy`) بترتيب حتمي | **`Semantic Cache`** فقط فوق بوابة عزل مستأجرين وبعتبة صارمة `>= 0.92` | وضع الطوابع الزمنية أو معرّفات الطلب المتغيرة في بداية الموجّه مما يكسر الكاش دائماً |
| **المهام غير الفورية** | **توجيه المهام الخلفية إلى `Batch API` (`50%` خصم)** خلال نافذة `24` ساعة | الاستدلال الفوري (`Sync`) حصراً للمسارات التفاعلية التي يقرؤها المستخدم لحظياً | إرسال فهرسة الوثائق والتلخيص الليلي وتقييم الجودة عبر المسار التفاعلي بالسعر الكامل |
| **ميزانية التفكير (`Reasoning`)** | ضبط **`reasoning_effort = low/none`** افتراضياً وتصعيده إلى `medium/high` للأسئلة التحليلية فقط | فصل مسار النماذج السريعة (`Mini`) عن نماذج الاستنتاج العميق (`Pro / Reasoning`) | تفعيل أعلى مستوى تفكير للأسئلة الشائعة (`FAQ`) فتدفع `3x–4x` رموز تفكير مخفية بلا فائدة |
| **ضبط الإنفاق والحوكمة** | **قواطع ميزانية لكل مستأجر (`80% / 90% / 100%`)** + تنقيح `PDPL` قبل التصدير | حدود إنفاق ساعية إضافية (`Hourly Anomaly Cap`) للمستأجرين الجدد أو عاليي التقلب | تشغيل مفتاح `API` مشترك بلا سقف لكل مستأجر أو الاعتماد على فاتورة نهاية الشهر لاكتشاف الاستنزاف |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُنشئ بنية تخزين مخبّأ متعددة الطبقات ومُعيد ترتيب مخصّصاً ونظام توجيه ديناميكي معقّداً إذا كانت فاتورة النماذج اللغوية لديك أقل من `$200` شهرياً لخدمة داخلية محدودة؛ لأن كلفة الهندسة والصيانة وثابت خوادم المتجهات (`Vector DB Base Cost`) ستفوق الوفر المحقق. في المقابل، فإن **قاطع الميزانية الصارم (`Hard Spend Cap`)** و**ضوابط خصوصية `SDAIA / PDPL`** إلزاميان منذ اليوم الأول مهما صغر حجم التشغيل لمنع حوادث الاستنزاف والتسريب.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    REQ["Tenant Request"] --> CAP{"Tenant Spend-Cap<br/>Circuit-Breaker"}
    CAP -- ">= 100%" --> BLK["429 HARD_CAP_BLOCK"]
    CAP -- "90% - 99%" --> DEG["DEGRADE_TO_FAST_MODEL"]
    CAP -- "< 90% (80% Soft Alert)" --> ROUTE["Sync vs Batch 50%<br/>+ Mini/Pro Router"]
    DEG --> LLM["Prompt-Cached LLM<br/>+ Bounded Reasoning Effort"]
    ROUTE --> LLM
    LLM --> INFRA["Vector DB + Embeddings<br/>+ Reranker Infra TCO"]
    INFRA --> GOV["SDAIA PDPL Redaction<br/>+ NIST AI RMF Audit JSON"]
```

### 1. معادلة التكلفة الشهرية الكلية (`Full AI Systems TCO`)

لحجم طلبات شهري $N$ ونسبة إصابة كاش دلالي $h_{\text{sem}}$، يكون عدد الطلبات المفوترة على النموذج $N_{\text{llm}} = N (1 - h_{\text{sem}})$. ولكل فئة نموذج $m \in \{\text{fast}, \text{pro}\}$ بحصة $w_m$ ومعامل دفعات غير متزامنة $B = (1 - \beta) + 0.5\beta$ (حيث $\beta$ حصة `Batch API`) ونسبة بادئة ثابتة $f_{\text{pre}}$ ومعدل إصابة كاش الموجّه $h_{\text{pc}}$:

$$T_{\text{in,eff}} = T_{\text{in}}\left[(1 - f_{\text{pre}}) + f_{\text{pre}}\left(h_{\text{pc}}\cdot \alpha_{\text{read}} + w_{\text{pc}}\cdot \alpha_{\text{write}} + (1 - h_{\text{pc}} - w_{\text{pc}})\right)\right]$$

$$C_{\text{LLM}} = \sum_{m} \frac{w_m N_{\text{llm}} B}{10^6}\Bigl[T_{\text{in,eff}}\cdot p_{\text{in}}^{(m)} + T_{\text{out}}(1 + \rho_{\text{reason}})\cdot p_{\text{out}}^{(m)}\Bigr]$$

حيث $\rho_{\text{reason}} \in \{0.0, 0.5, 1.5, 3.0\}$ هو مضاعف رموز التفكير المخفية حسب `reasoning_effort`. وتُضاف إليها تكلفة البنية التحتية الداعمة للحصول على التكلفة الكلية الحقيقية:

$$C_{\text{TCO}} = C_{\text{LLM}} + \underbrace{\bigl(C_{\text{vdb,base}} + V_M \cdot p_{\text{vdb}}\bigr)}_{\text{Vector DB}} + \underbrace{\frac{N \cdot T_{\text{q,emb}} + T_{\text{ingest}}}{10^6}\cdot p_{\text{emb}}}_{\text{Embeddings}} + \underbrace{\frac{N_{\text{llm}}}{1000}\cdot p_{\text{rerank}}}_{\text{Reranker}}$$

### 2. دالة قاطع دائرة الميزانية (`Progressive Spend-Cap Circuit-Breaker`)

لنسبة استهلاك متوقعة $u = \frac{S_{\text{cur}} + c_{\text{req}}}{B_{\text{monthly}}}$:

$$\text{State}(u) = \begin{cases} \text{OK}, & u < 0.80 \\ \text{SOFT\_ALERT}, & 0.80 \le u < 0.90 \\ \text{DEGRADE\_TO\_FAST\_MODEL}, & 0.90 \le u < 1.00 \\ \text{HARD\_CAP\_BLOCK (HTTP 429)}, & u \ge 1.00 \end{cases}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخم فاتورة رموز التفكير بصمت** | تضاعف الفاتورة `3x` رغم ثبات عدد الطلبات وطول الإجابات الظاهرة | تفعيل `reasoning_effort = medium/high` على مهام تصنيف واستخراج بسيطة | قصر التفكير العميق على الاستعلامات المعقدة وتتبع `llm_reasoning_overhead_cost_usd` مستقلاً |
| **2. كسر التخزين المخبّأ للموجّه (`0% Hit`)** | ارتفاع كلفة الإدخال رغم استخدام نفس النظام والسياسات | حقن طابع زمني أو معرّف مستخدم متغير في أول `System Prompt` | تثبيت البادئة المشتركة في المقدمة ووضع السياق المتغير في النهاية لضمان تطابق البادئة |
| **3. تجاهل تكلفة البنية الداعمة في `TCO`** | انخفاض فاتورة `LLM` بنسبة `85%` بينما تبقى الفاتورة الإجمالية مرتفعة | احتساب سعر الرموز فقط وإغفال رسوم `Vector DB` و`Reranker` الثابتة والمتغيرة | نمذجة `infra_total_cost_usd` صراحةً ومراجعة جدوى `Reranker` عند الأحجام الضخمة |
| **4. استنزاف ميزانية الشهر في ساعة واحدة** | قفزة صرف مفاجئة من مستأجر واحد أو عميل في حلقة `Retry` | غياب قاطع إنفاق تدريجي لكل مستأجر والاعتماد على تنبيه بريد يومي | تفعيل `evaluate_tenant_spend_cap()` عند `80%` و`90%` و`100%` داخل بوابة الخدمة مباشرةً |
| **5. مخالفة `SDAIA / PDPL` في السجلات** | ظهور أرقام هوية وطنية أو `IBAN` في ملفات التدقيق والمراقبة السحابية | تفعيل التسجيل الخام للنصوص لتتبع الكلفة دون طبقة تنقيح مسبقة | فرض تنقيح `PII` والأسرار قبل أي تصدير وتوثيق الإقامة الجغرافية للبيانات في `worksheet.md` |

---

## التطبيق العملي (`worksheet.md` + `examples/`)

```bash
# 1. تشغيل محرك FinOps TCO على حجم 50 ألف طلب شهرياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/finops_cost_model.py --requests 50000

# 2. توليد تقرير التدقيق الحتمي بصيغة JSON لسيناريو التوسع (250 ألف طلب)
PYTHONDONTWRITEBYTECODE=1 python3 examples/finops_cost_model.py --requests 250000 --json

# 3. تشغيل بوابة اختبارات إثبات البناء (11 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_finops_governance_checkpoint.py
```

### توزيع الوقت المقترح (105 دقائق)

1. **مفاهيم `TCO` وحوكمة `PDPL` و`NIST AI RMF` (25 دقيقة):** استيعاب أثر `Prompt Caching`، و`Batch API 50%`، ورموز التفكير، وبنية المتجهات.
2. **التحليل المالي البرمجي (30 دقيقة):** تشغيل [`examples/finops_cost_model.py`](examples/finops_cost_model.py) على أحجام `50k` و`250k` وقراءة مئينيات الذيل `p95/p99`.
3. **استكمال ورقة دراسة الحالة (35 دقيقة):** تعبئة جميع الخانات الفارغة في [`worksheet.md`](worksheet.md) وقرار الإطلاق التنفيذي (`Go / No-Go`).
4. **التحقق الآلي والواجب (15 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_finops_governance_checkpoint.py`](tests/test_finops_governance_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع حوكمة واقتصاديات تشغيل الذكاء الاصطناعي
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني للسياسات والأخلاقيات والحوكمة في المملكة العربية السعودية.
- [SDAIA — Personal Data Protection Law (PDPL Official English Text PDF)](https://sdaia.gov.sa/en/SDAIA/about/Documents/Personal%20Data%20English%20V2-23April2023-%20Reviewed-.pdf) — النص الرسمي لنظام حماية البيانات الشخصية السعودي وضوابط التقليل والنقل والإبلاغ.
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار القياسي العالمي لإدارة مخاطر الذكاء الاصطناعي عبر الوظائف الأربع (`Govern`، `Map`، `Measure`، `Manage`).
- [OpenAI API — Batch API Guide (50% Cost Discount)](https://developers.openai.com/api/docs/guides/batch) — الدليل الرسمي لجدولة المهام غير المتزامنة بخصم `50%` خلال `24` ساعة.
- [OpenAI API — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — شرح آلية التخزين المخبّأ التلقائي للبادئة الثابتة وخفض زمن الاستجابة والتكلفة.
- [Claude Docs — Batch Processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) — معالجة الدفعات غير المتزامنة بخصم `50%` مع التخزين المخبّأ للموجّه.
- [Pydantic v2 — Official Documentation](https://docs.pydantic.dev/latest/) — التحقق الصارم من عقود التكلفة والميزانيات باستخدام `ConfigDict(extra="forbid")`.

### شروحات مرئية مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *خفض تكلفة الاستدلال واستهلاك الذاكرة دون التضحية بجودة النموذج.*
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — *كفاءة الاستدلال وتكلفة الرموز والأنظمة الإنتاجية للنماذج اللغوية.*

[المحطة السابقة: الاعتمادية واختبارات التحمل](../17-reliability-and-load-testing/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التقييم الإنتاجي والاستجابة للحوادث](../19-production-evaluation-and-incident-response/README.md)
