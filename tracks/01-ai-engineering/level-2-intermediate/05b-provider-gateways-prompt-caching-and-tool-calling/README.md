[المحطة السابقة: خدمات FastAPI والبرمجة غير المتزامنة](../05-fastapi-and-async-services/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التمثيلات الدلالية والبحث الدلالي](../06-embeddings-and-semantic-search/README.md)

# بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات (`Provider Gateways`، `Prompt Caching`، `Reasoning Budgets` & `Typed Tool Calling`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-2-intermediate/05b-provider-gateways-prompt-caching-and-tool-calling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` قرارات معمارية ومفاضلات البوابات + `45 د` بناء البوابة الثنائية والتخزين المؤقت للموجه في Colab + `40 د` توجيه ميزانية الاستدلال واستدعاء الأدوات الصارم + `35 د` بوابة `pytest`) |
| **المتطلبات السابقة** | خدمات FastAPI والبرمجة غير المتزامنة ([`05-fastapi-and-async-services`](../05-fastapi-and-async-services/README.md)) |
| **الحزم الفعلية** | `httpx>=0.27`، `pydantic>=2.9`، `tiktoken>=0.8`، `tenacity>=9.0`، `respx>=0.21`، `pytest-asyncio` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/provider_gateway.py`](examples/provider_gateway.py) · [`examples/fixtures/recorded_gateway_cassette.json`](examples/fixtures/recorded_gateway_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_gateway_checkpoint.py`](tests/test_gateway_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

قبل بناء خطوط الاسترجاع المعزز للتوليد (`RAG`) في المحطات القادمة، يواجه كل مهندس ذكاء اصطناعي طبقة حاسمة تفصل بين خدمته الخلفية ومزودي النماذج: **طبقة بوابة المزودين (`Provider Gateway`)**.

عند استدعاء مزوّد واحد مباشرةً عبر `SDK` مبعثر في أنحاء الشيفرة تظهر أربع مشكلات إنتاجية مكلفة:
1. **تشتّت العقود بين المزودين:** واجهة `OpenAI Responses API` (`POST /v1/responses`) تستخدم حقول `instructions` و`output` و`input_tokens` شاملة للرموز المخبّأة، بينما تستخدم واجهة `Anthropic Messages API` (`POST /v1/messages`) مصفوفة كتل `system` مع `cache_control` وحقول `usage` تراكمية (`input_tokens + cache_creation_input_tokens + cache_read_input_tokens`)؛ مما يكسر التحويل التلقائي (`Failover`) وحساب الكلفة عند أي انقطاع `503`.
2. **تدمير الذاكرة المخبئية للموجه (`Silent Cache Busting`):** حقن الطابع الزمني (`2026-12-19T20:01:45Z`) أو معرّف الجلسة (`session_id`) داخل موجه النظام، أو تغيّر ترتيب تعريفات الأدوات بين طلب وآخر، يغيّر البايتات الأولى للبادئة فيُهبط نسبة إصابة الذاكرة المخبئية (`Cache Hit Ratio`) من `85%` إلى `0%` دون أي رسالة خطأ!
3. **إهدار ميزانية الاستدلال (`Reasoning Over-Provisioning`):** توجيه استعلام بحث بسيط إلى مستوى استدلال عالٍ (`reasoning.effort="high"` أو `budget_tokens=2560`) يضاعف الكلفة `10x` ويرفع الكمون إلى `8s+` بلا فائدة نوعية.
4. **استدعاء أدوات غير مقيّد بالمخطط (`Unvalidated Tool Execution`):** تنفيذ أداة باسم أرسله النموذج أو بمعاملات `JSON` غير محققة يفتح ثغرات تنفيذ أوامر غير مصرح بها (`Privilege Escalation`) أو أعطالاً مفاجئة في وقت التشغيل.

> **حدود النطاق المعماري (`Scope Boundary`):**
> تغطي هذه المحطة **استدعاء الأدوات المهيكَل أحادي الجولة (`Single-Turn Typed Tool Calling`)** — أي استدعاء واحد عبر البوابة يتبعه تحقق صارم بمخطط `Pydantic v2` (`extra="forbid"`) وتنفيذ حتمي لأدوات قراءة فقط (`Read-Only`) وإرجاع غلاف `ToolCallResult`. أما **حلقات الوكلاء متعددة الخطوات (`Multi-Step Agent Loops`)** والذاكرة طويلة المدى وخوادم `MCP` وأذونات الكتابة، فمسارها المخصص هو [**المسار 05 — الوكلاء الأذكياء (`Agentic AI`)**](../../../05-agentic-ai/README.md).

### التوصية الإنتاجية الافتراضية (أواخر 2026) ومفاضلات بوابات المزودين

| قرار البوابة | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **معمارية البوابة** | **بوابة داخلية نحيفة فوق `httpx.AsyncClient`** (`~300` سطر موثق باختبارات `respx` + `Pydantic v2`) تمنحك تحكماً كاملاً بعقود `Responses` و`Messages` وأغلفة الأدوات | اختر **Cloudflare AI Gateway** إذا أردت تخزيناً مؤقتاً وحدود معدل ومراقبة على الحافة دون تشغيل خادم إضافي؛ واختر **LiteLLM Proxy** أو **Portkey** عندما تدير `10+` فرقاً وميزانيات ومفاتيح افتراضية متعددة (`Multi-Tenant Virtual Keys`) | تمرير كل حركة المرور عبر وكيل ثقيل (`Heavy Proxy`) دون اختبار فشل الكمون المضاف أو التبعية لميزات مزوّد مفقودة |
| **التخزين المؤقت للموجه (`Prompt Caching`)** | ترتيب حتمي ثابت: **تعليمات النظام ← مخططات الأدوات المرتبة أبجدياً ← السياق الثابت ← رسالة المستخدم المتغيرة** + تحقق بصمة `SHA-256` للبادئة | فعّل `cache_control: {"type": "ephemeral"}` صراحةً في Anthropic على الكتل التي تتجاوز عتبة التخزين المؤقت، واعتمد التطابق التلقائي للبادئة في OpenAI (`>= 1024` رمز) | وضع التاريخ والوقت أو `request_id` أو بيانات المستخدم داخل `system_prompt` |
| **توجيه ميزانية الاستدلال** | مصفوفة توجيه صريحة (`low` / `medium` / `high`) محكومة بحد أقصى للكمون (`max_latency_ms`) والكلفة (`max_cost_usd`) مع خفض تلقائي للمستوى (`Graceful Downgrade`) | تثبيت مستوى `low` بلا استدلال مطول لمسارات التصنيف السريع واستخراج الكيانات | إرسال كل الطلبات بنموذج استدلالي ثقيل أو ضبط `max_tokens <= thinking.budget_tokens` في Anthropic |
| **استدعاء الأدوات (`Tool Calling`)** | قائمة بيضاء صريحة (`TypedToolRegistry`) + تصدير مخططات `Pydantic v2` (`model_json_schema()`, `extra="forbid"`) + رفض آمن (`rejected_unknown_tool` / `rejected_invalid_args`) | الانتقال إلى `MCP` وحلقات التحقق والموافقة البشرية (`HITL`) عند الحاجة لأدوات كتابة متعددة الخطوات في المسار `05` | استخدام `eval` أو استدعاء دوال بالانعكاس (`getattr`) على الاسم القادم من النموذج مباشرة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ بوابة متعددة المزودين أو طبقة تحويل تلقائي (`Failover`) إذا كنت في مرحلة نموذج أولي داخلي لمنتج واحد يعتمد على ميزة حصرية لمزوّد واحد ولا يملك حركة مرور إنتاجية بعد، ولا تُفعّل التخزين المؤقت للموجه في مهام ذات بادئة قصيرة (`< 1024` رمزاً) أو طلبات منفردة غير متكررة؛ لأن كلفة كتابة الذاكرة المخبئية في Anthropic (`1.25x`) لن تتعافى إذا لم يُرسل طلب ثانٍ يقرأ البادئة نفسها خلال نافذة الصلاحية (`TTL`).

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    REQ["GatewayRequest (System + Static Context + User Turn)"] --> PRE["PromptPrefixBuilder<br/>Order: System -> Sorted Tools -> Static Context<br/>Compute prefix_sha256 + Hazard Audit"]
    PRE --> ROUTER["ReasoningBudgetRouter<br/>low / medium / high + SLA & Cost Guardrails"]
    ROUTER -- "Guardrail Exceeded" --> ERR_B["BudgetGuardrailExceededError"]
    ROUTER -- "Plan Approved" --> GW["ProviderGateway (httpx.AsyncClient + tenacity)"]
    GW -- "Primary: OpenAI /v1/responses" --> OAI{"HTTP 200?"}
    OAI -- "400 / 401 Permanent" --> FAIL_P["Fail Fast (0 retries, 0 failover)"]
    OAI -- "429 / 503 Exhausted" --> ANT["Failover: Anthropic /v1/messages<br/>(cache_control: ephemeral)"]
    OAI -- "200 OK" --> NORM["Normalize Usage + Cache USD Savings"]
    ANT --> NORM
    NORM --> TC{"Emitted Tool Call?"}
    TC -- "No" --> OUT["Canonical GatewayResponse"]
    TC -- "Yes" --> REG["TypedToolRegistry (Pydantic extra='forbid')<br/>Execute Read-Only OR Safe Rejection Envelope"]
    REG --> OUT
```

### 1. معادلة كلفة التخزين المؤقت للموجه وتوحيد حساب المزودين

بعد توحيد رموز الإدخال إلى ثلاث مكونات غير متداخلة: رموز غير مخبّأة $T_{\text{uncached}}$، ورموز كتابة مخبئية $T_{\text{write}}$، ورموز قراءة مخبئية $T_{\text{read}}$، مع رموز المخرجات $T_{\text{out}}$، تُحسب الكلفة الفعلية مقابل خط الأساس دون تخزين مؤقت كما يلي:

$$C_{\text{cached}} = \frac{p_{\text{in}}}{10^6}\Big(T_{\text{uncached}} + m_{\text{write}}\, T_{\text{write}} + m_{\text{read}}\, T_{\text{read}}\Big) + \frac{p_{\text{out}}}{10^6}\, T_{\text{out}}$$

$$C_{\text{baseline}} = \frac{p_{\text{in}}}{10^6}\Big(T_{\text{uncached}} + T_{\text{write}} + T_{\text{read}}\Big) + \frac{p_{\text{out}}}{10^6}\, T_{\text{out}}, \qquad \text{Savings\%} = \frac{C_{\text{baseline}} - C_{\text{cached}}}{C_{\text{baseline}}} \times 100$$

حيث:
- في **OpenAI** (`gpt-4.1-mini`، `o4-mini`): تكون قيمة `usage.input_tokens` **شاملة** (`T_uncached = input_tokens - cached_tokens`) مع $m_{\text{write}} = 1.00$ و$m_{\text{read}} = 0.25$ (خصم `75%` على رموز الإدخال المخبّأة).
- في **Anthropic** (`claude-sonnet-4-20250514`، `claude-3-5-haiku-20241022`): تكون الحقول **تراكمية** (`T_total = input_tokens + cache_creation_input_tokens + cache_read_input_tokens`) مع $m_{\text{write}} = 1.25$ (علاوة كتابة `25%`) و$m_{\text{read}} = 0.10$ (خصم `90%` عند القراءة).

### 2. نقطة التعادل (`Break-Even Call Count`) للتخزين المؤقت مع علاوة الكتابة

لمعرفة أقل عدد من الطلبات $N^*$ داخل نافذة `TTL` يحقق وفراً صافياً على البادئة المخبّأة في Anthropic ($m_{\text{write}} = 1.25$، $m_{\text{read}} = 0.10$):

$$m_{\text{write}} + (N - 1)\, m_{\text{read}} < N \implies N > \frac{m_{\text{write}} - m_{\text{read}}}{1 - m_{\text{read}}} = \frac{1.25 - 0.10}{1 - 0.10} \approx 1.28 \implies N^* = 2$$

أي أن **الطلب الثاني وحده** داخل نافذة الصلاحية يُغطي علاوة الكتابة بالكامل ويبدأ بتحقيق وفر فوري يتصاعد سريعاً مع كل طلب تالٍ.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. كسر الذاكرة المخبئية بالطابع الزمني** | بقاء `cache_read_input_tokens == 0` في كل طلب رغم تطابق تعليمات النظام ظاهرياً | حقن `timestamp` أو `request_id` أو `UUID` داخل `system_prompt` | نقل البيانات المتغيرة إلى `request_metadata` في دور المستخدم، وفحص `prefix_sha256` و`detect_prefix_cache_hazards()` في الاختبارات |
| **2. تبدّل ترتيب تعريفات الأدوات** | هبوط مفاجئ في `cache_hit_ratio` بعد إعادة تشغيل الخدمة | تصدير `tools` من `set` أو قاموس غير مرتب المفاتيح | فرز الأدوات أبجدياً حسب الاسم مع `json.dumps(..., sort_keys=True)` قبل الإرسال |
| **3. تضخّم كلفة التقارير بسبب اختلاف `usage`** | ظهور تكلفة OpenAI أعلى من الفاتورة الفعلية أو حساب Anthropic ناقصاً | معاملة `input_tokens` في OpenAI كحقل تراكمي أو في Anthropic كحقل شامل | توحيد الحقول عبر `normalize_provider_payload()` إلى `uncached` + `cache_creation` + `cache_read` |
| **4. رفض طلبات التفكير الممتد في Anthropic** | خطأ `HTTP 400` عند تفعيل `thinking.budget_tokens` | ضبط `max_tokens <= thinking.budget_tokens` | فرض تحقق `Pydantic` (`max_output_tokens > reasoning_budget_tokens`) داخل `ReasoningRoutePlan` |
| **5. تنفيذ أداة مختلقة أو معاملات محقونة** | استثناء `KeyError` أو سلوك غير متوقع عند استدعاء النموذج لأداة بحقل زائد | تمرير `arguments` الخام إلى الدالة دون قائمة بيضاء أو تحقق صارم | قصر التنفيذ على `TypedToolRegistry` ومخططات `ConfigDict(extra="forbid")` مع أغلفة `rejected_unknown_tool` و`rejected_invalid_args` |
| **6. التحويل التلقائي عند خطأ `401/400`** | إخفاء خطأ مفتاح منتهي الصلاحية أو طلب فاسد وتكرار الفشل على المزوّد الثاني | تشغيل `Failover` لكل استثناء دون التمييز بين `TRANSIENT` و`PERMANENT` | حصر الإعادة والتحويل على `TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}` فقط |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/provider_gateway.py`](examples/provider_gateway.py) بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** عند توفير `OPENAI_API_KEY` أو `ANTHROPIC_API_KEY` عبر `Colab Secrets` (`google.colab.userdata`) أو متغيرات البيئة مع `force_offline=False`، يُرسل `ProviderGateway` طلبات `httpx.AsyncClient` فعلية إلى `POST /v1/responses` و`POST /v1/messages`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يُركّب `respx.MockRouter` معزولاً يقرأ استجابات OpenAI وAnthropic المسجلة في [`examples/fixtures/recorded_gateway_cassette.json`](examples/fixtures/recorded_gateway_cassette.json) مع حقن تسلسلات أعطال `429` و`401` و`503` حتمية لاختبار الإعادة والتحويل التلقائي وحسابات `tiktoken` دون أي كلفة.

```bash
# تشغيل العرض التطبيقي (ثبات البادئة + وفر التخزين المؤقت + التحويل التلقائي + استدعاء الأدوات)
PYTHONDONTWRITEBYTECODE=1 python3 examples/provider_gateway.py

# تشغيل بوابة اختبارات إثبات البناء (10 اختبارات شاملة للبوابة والأدوات)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_gateway_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **القراءة ومفاضلات البوابات (30 دقيقة):** مقارنة البوابة الداخلية النحيفة مع `LiteLLM` و`Cloudflare AI Gateway`، واستيعاب معادلة التعادل $N^* = 2$ وحدود استدعاء الأدوات أحادي الجولة.
2. **التخزين المؤقت للموجه وتوحيد المزودين في Colab (45 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لمقارنة `prefix_sha256` السليم مقابل المكسور بالطابع الزمني وحساب الوفر الفعلي بالدولار.
3. **توجيه ميزانية الاستدلال والأدوات المهيكلة (40 دقيقة):** تجربة خفض المستوى التلقائي تحت قيود الكمون والكلفة، وتحقق التحويل التلقائي `OpenAI 503 -> Anthropic`، واختبار رفض الأدوات غير المسجلة والمعاملات الزائدة.
4. **بوابة إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في الدفتر وخطوات [`assignment.md`](assignment.md) واجتياز `pytest -v tests/test_gateway_checkpoint.py` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI API — Function Calling (Tools) Guide](https://developers.openai.com/api/docs/guides/function-calling) — المرجع الرسمي لتعريف مخططات الأدوات الصارمة (`strict: true`) ومعالجة عناصر `function_call` في Responses API.
- [OpenAI API — Reasoning Models & Effort Budgets](https://developers.openai.com/api/docs/guides/reasoning) — دليل ضبط معامل `reasoning.effort` وإدارة ميزانية رموز الاستدلال.
- [OpenAI API — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — قواعد تطابق البادئة الثابتة (`>= 1024` رمز) وقراءة `input_tokens_details.cached_tokens`.
- [Claude Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — مواصفة تعريف `input_schema` ومعالجة كتل `tool_use` في Anthropic Messages API.
- [Claude Docs — Extended Thinking & Budget Tokens](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) — ضبط `thinking.budget_tokens` وعلاقته الصارمة بسقف `max_tokens`.
- [Claude Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — استخدام `cache_control: {"type": "ephemeral"}` وفهم الفوترة التراكمية (`1.25x` كتابة و`0.10x` قراءة).
- [Claude API Reference — Messages Endpoint](https://platform.claude.com/docs/en/api/messages) — المرجع التفصيلي لعقد `POST /v1/messages` وترويسات `x-api-key` و`anthropic-version`.
- [Pydantic v2 — JSON Schema Export](https://pydantic.dev/docs/validation/latest/concepts/json_schema/) — توليد مخططات JSON الصارمة (`model_json_schema()`) مباشرة من نماذج بايثون.
- [Cloudflare AI Gateway — Overview & Caching/Routing](https://developers.cloudflare.com/ai-gateway/) — مرجع عملي لبوابة حافة مُدارة تجمع التخزين المؤقت والتحويل التلقائي والمراقبة.
- [LiteLLM — Open-Source AI Gateway Proxy](https://docs.litellm.ai/docs/proxy/quick_start) — مرجع بديل مفتوح المصدر لإدارة المفاتيح الافتراضية والميزانيات عبر فرق متعددة.

### مرجع مرئي اختياري (تعمق إضافي خارج وقت المحطة)
- [Andrej Karpathy — Let's Build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN — لفهم آلية ترميز BPE التي يعتمد عليها حساب الرموز وتكلفة التخزين المؤقت)*.

[المحطة السابقة: خدمات FastAPI والبرمجة غير المتزامنة](../05-fastapi-and-async-services/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التمثيلات الدلالية والبحث الدلالي](../06-embeddings-and-semantic-search/README.md)
