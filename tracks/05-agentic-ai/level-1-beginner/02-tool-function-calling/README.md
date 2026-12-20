[المحطة السابقة: سير العمل الوكيلي المركب](../01b-composable-agentic-workflows/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات البرمجة ومخططات JSON للأدوات](../03-apis-and-json-schemas/README.md)

# المحطة 02 — استدعاء الأدوات والدوال (`Tool & Function Calling`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/02-tool-function-calling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` مفاهيم وقرارات معمارية + `45 د` بناء وتجربة Colab + `20 د` كسر وتشخيص أخطاء الأدوات + `30 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | [سير العمل الوكيلي المركب (`01b-composable-agentic-workflows`)](../01b-composable-agentic-workflows/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) · [`examples/fixtures/recorded_tool_calls_cassette.json`](examples/fixtures/recorded_tool_calls_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_tool_calling_checkpoint.py`](tests/test_tool_calling_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

النموذج اللغوي لا ينفّذ الدوال بنفسه أبداً؛ بل يُصدر طلب استدعاء مهيكلاً بصيغة `JSON` يحدد فيه اسم الأداة ومعاملاتها، بينما يظل تطبيقك هو الحارس الوحيد الذي يتحقق من الصلاحيات والأنواع وينفّذ الأداة ويعيد النتيجة إلى النموذج. في بيئات الإنتاج، تنهار تطبيقات استدعاء الأدوات الساذجة لثلاثة أسباب متكررة:

1. **التحقق اليدوي المتساهل وفخ `bool` كعدد صحيح في بايثون:** في لغة Python يرث النوع `bool` من `int` (`isinstance(True, int) == True`)، كما تقبل النماذج غير المقيدة حقولاً زائدة غير معلنة أو قيماً خارج النطاق (`downtime_minutes=-15`) فتتسلل بيانات فاسدة إلى حسابات مالية أو تشغيلية.
2. **انغلاق العقود على مزوّد واحد وكسر الوضع الصارم (`strict: true`):** تفرض واجهة `OpenAI Responses API` في الوضع الصارم (`strict: true`) قواعد تكرارية دقيقة (`additionalProperties: false`، وتضمين جميع الحقول في `required`، وحذف مفاتيح `default`، وتجريد `$ref` من أي مفاتيح مرافقة)، بينما تعتمد واجهة `Anthropic tool_use` بنية `input_schema`. كتابة هذه المخططات يدوياً يسبب انجرافاً دائماً بين الكود والمخطط.
3. **إسقاط الحلقة عند أول خطأ بدلاً من التصحيح الذاتي المهيكل:** إذا استدعى النموذج أداة غير مسجلة أو مرّر معاملات مخالفة، فإن رفع استثناء يوقف البرنامج يهدر الجلسة، بينما إرجاع حمولة خطأ مهيكلة (`is_error=true` + `error_code` + `hint` توجيهي) يتيح للنموذج تصحيح الاستدعاء آلياً في الدورة التالية.

بنهاية هذه المحطة ستبني وتختبر منظومة استدعاء أدوات إنتاجية تقوم بما يلي:
- ترقية `ToolRegistry` بعقود `Pydantic v2` صارمة (`ConfigDict(extra="forbid")` و`StrictInt` مع حارس صريح لرفض `bool` كعدد صحيح) لأدوات تشغيل حقيقية: `calculate_sla_credit` و`lookup_service_owner` و`check_service_slo`.
- تصدير عقود الأدوات آلياً بصيغتي المزوّدين الرئيسيين من مصدر حقيقة واحد: **`OpenAI Responses API`** (مع التحويل التكراري `enforce_openai_strict_schema()`) و**`Anthropic tool_use`**.
- تنفيذ **استدعاء الأدوات المتوازي (`Parallel Tool Calling`)** لعدة استدعاءات في دورة واحدة، وحلقة **متعددة الدورات (`Multi-Turn`)** عبر `httpx` و`respx` VCR مع **التصحيح الذاتي عبر أخطاء مهيكلة**.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة النظام | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تعريف عقود الأدوات** | نماذج `Pydantic v2` صارمة (`ConfigDict(extra="forbid")` + `StrictInt` + حارس `bool`) لكل أداة | `Zod` عند البناء في بيئة `TypeScript / Node.js` | كتابة قواميس `JSON Schema` يدوياً أو استخدام `eval()` / `getattr()` الديناميكي |
| **التصدير متعدد المزوّدين** | `OpenAI Responses API` (`type="function"`, `strict=True`) عبر تحويل تكراري، مع محوّل جاهز لصيغة `Anthropic tool_use` (`input_schema`) | بروتوكول `MCP` (`FastMCP`) عند مشاركة الأدوات نفسها عبر عدة مضيفين أو فرق (المحطة `07`) | الاعتماد على `model_json_schema()` الخام مع `strict: true` دون حذف `default` وتنظيف `$ref` |
| **أداء الاستعلامات المتعددة** | تفعيل `parallel_tool_calls=True` وتنفيذ الدفعة في دورة واحدة مع ربط كل نتيجة بمعرف `call_id` | تنفيذ تسلسلي صريح فقط للأدوات التي يعتمد كل منها على مخرجات الآخر أو التي تعدّل الحالة | إجبار النموذج على دورة شبكة منفصلة لكل أداة قراءة مستقلة |
| **معالجة أخطاء الأدوات** | إرجاع حمولة `ToolResult` مهيكلة (`is_error=True` + `error_code` + `hint` + `validation_details`) ضمن سقف `max_turns` | تصعيد فوري لبشري عند أخطاء التفويض أو تلف البنية المتكرر | ابتلاع الاستثناءات بصمت أو إرجاع `traceback` كامل يسرّب مسارات الخادم |
| **اختبارات التكامل المستمر** | شرائط HTTP JSON مسجلة (`VCR Cassette`) تُركّب عبر `respx` فوق `httpx` الحقيقي | اختبار حي يومي محدود الميزانية (`Nightly Live Check`) على حالات حرجة | عبارات `if/elif` نصية تتظاهر بأنها نموذج لغوي داخل الاختبارات |

> **معاينة معمارية: استدعاء الأدوات بصيغة `JSON` مقابل `CodeAct` (تمهيد للمحطة `07b`)**
> في أواخر 2026 يبرز نمطان رئيسيان لتشغيل الوكلاء:
> - **استدعاء الأدوات المهيكل (`JSON Tool Calling` — محور هذه المحطة):** يختار النموذج أداة من سجل محدد ويمرّر معاملات خاضعة لمخطط صارم. يتميز بسطح هجوم ضيق وقابلية تدقيق عالية وملاءمة تامة لعمليات الأعمال المقيدة (حساب تعويض، استعلام مالك خدمة، إنشاء تذكرة).
> - **التنفيذ عبر الشيفرة (`CodeAct` — مثل `smolagents` في المحطة `07b`):** يكتب النموذج شيفرة Python صغيرة داخل بيئة معزولة (`Sandbox`) لتركيب عدة أدوات مع حلقات وتصفية بيانات متوسطة دون نقل كل البيانات عبر نافذة السياق. ينجح `CodeAct` في تحليل البيانات المركب والاستكشاف المتعدد الخطوات، لكنه يفرض عبء عزل أمني أعلى (حاويات معزولة ومنع وصول الشبكة والملفات). القاعدة العملية: ابدأ بنمط `JSON Tool Calling` الصارم للعمليات التشغيلية المحكومة، وانتقل إلى `CodeAct` فقط حين تصبح عمليات الربط والتحويل الوسيطة مكلفة ومكررة.

> **متى لا تستخدم استدعاء الأدوات؟ (`When NOT to Use`)**
> لا تُدخل نموذجاً لغوياً وحلقة استدعاء أدوات إذا كان مسار التنفيذ **حتمياً وثابت الخطوات** (مثل استدعاء ثلاث نقاط REST بالترتيب نفسه لكل تذكرة واردة). في هذه الحالة فإن كتابة دالة Python عادية أسرع بعشرات المرات، وتكلفتها صفرية من رموز السياق، ولا تحتمل أي هلوسة في الأسماء أو المعاملات. كذلك لا تمنح النموذج أدوات كتابة أو حذف مباشرة دون طبقة تفويض ومفاتيح عدم تكرار (`Idempotency-Key`) التي سنبنيها في المحطة `03`.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    U["User Prompt"] --> L["ToolCallingAgentLoop (httpx POST)"]
    L --> R{"Responses API Output"}
    R -- "function_call batch (1..k)" --> P["ToolRegistry.dispatch_parallel"]
    P --> V{"Pydantic v2 + bool Guard"}
    V -- "Valid" --> EXEC["Execute Registered Tool"]
    V -- "Invalid / Unknown" --> ERR["ToolResult (is_error=True + error_code + hint)"]
    EXEC --> OK["ToolResult (is_error=False + output)"]
    OK --> F["Append function_call_output by call_id"]
    ERR --> F
    F --> L
    R -- "output_text (Final)" --> ANS["Return AgentRunTrace"]
```

### 1. أثر الاستدعاء المتوازي (`Parallel Tool Calling`) على الكمون

عندما يحتاج الوكيل إلى استدعاء $k$ أدوات قراءة مستقلة (مثل استعلام مالك الخدمة، وفحص `SLO`، وحساب تعويض `SLA`) بزمن استجابة $t_i$ لكل أداة وزمن دورة نموذج واحد $t_{\text{llm}}$، فإن مقارنة التنفيذ التسلسلي بالتنفيذ المتوازي في دورة واحدة تعطي:

$$T_{\text{seq}} = k \, t_{\text{llm}} + \sum_{i=1}^{k} t_i \qquad \text{vs.} \qquad T_{\text{par}} = t_{\text{llm}} + \max_{1 \le i \le k} t_i + t_{\text{overhead}}$$

فإذا كان $k = 3$ وزمن كل دورة نموذج $t_{\text{llm}} = 800\text{ ms}$ وأزمنة الأدوات $[120, 180, 90]\text{ ms}$، يهبط الزمن الكلي من $2790\text{ ms}$ تسلسلياً إلى نحو $1000\text{ ms}$ متوازياً (تسريع يفوق $2.7\times$ مع توفير دورتين كاملتين من رموز السياق المتكرر).

### 2. أثر رسائل الخطأ المهيكلة على موثوقية التصحيح الذاتي

إذا كان احتمال استدعاء الأداة بصورة صحيحة من المحاولة الأولى هو $p_1$، وكان احتمال تصحيح النموذج للاستدعاء عند تزويده بحمولة خطأ مهيكلة (`error_code` + `hint` + `validation_details`) هو $p_{\text{fix}}$، فإن احتمال النجاح خلال دورة تصحيح واحدة هو:

$$P_{\text{recover}} = p_1 + (1 - p_1)\,p_{\text{fix}}$$

فعند $p_1 = 0.88$ و$p_{\text{fix}} = 0.90$ ترتفع موثوقية التنفيذ إلى $0.988$ مقارنة بتوقف الجلسة عند $0.88$ عند غياب رسائل التوجيه المهيكلة.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب `True/False` كأرقام صحيحة** | `downtime_minutes=True` يُحسب كدقيقة واحدة (`1.5 SAR` أو `4.0 SAR`) بصمت | في Python يُعد `bool` فئة فرعية من `int` | استخدام `StrictInt` مع `@field_validator(..., mode="before")` يرفض `isinstance(v, bool)` صراحة برسالة خطأ واضحة |
| **2. رفض `OpenAI strict: true` بخطأ `HTTP 400`** | رسالة API تشير إلى وجود مفتاح `default` أو غياب `required` داخل `$defs` أو وجود `description` بجوار `$ref` | تمرير `model_json_schema()` الخام مباشرة إلى `parameters` | تحويل المخطط تكرارياً عبر `enforce_openai_strict_schema()` لحذف `default` وفرض `additionalProperties: false` وتجريد `$ref` |
| **3. هلوسة اسم أداة غير مسجلة** | خطأ `KeyError` يسقط الخدمة أو ثغرة عند محاولة استدعاء ديناميكي عبر `globals()` | غياب سجل مقيد بقائمة بيضاء (`ToolRegistry`) | حصر الاستدعاء في قاموس الأدوات المسجلة فقط وإرجاع `UNKNOWN_TOOL` مع قائمة الأدوات المتاحة في `hint` |
| **4. كسر الربط بين الطلب والنتيجة في الدفعات المتوازية** | النموذج يخلط نتائج `lookup_service_owner` مع `check_service_slo` أو ترفض الواجهة الرسالة | إسقاط `call_id` أو عدم إرسال `function_call_output` لكل `function_call` | حفظ `call_id` داخل `ToolResult` وإرفاق `function_call_output` مطابق لكل استدعاء في الدفعة بالترتيب |
| **5. حلقة تصحيح لانهائية تستنزف الرصيد** | تكرار نفس الاستدعاء الخاطئ عشرات المرات دون توقف | غياب سقف `max_turns` أو غياب تفاصيل الحقول المخالفة في الخطأ | فرض `max_turns` صارم (`MaxTurnsExceededError`) وتضمين `validation_details` و`hint` دقيقين |
| **6. انقطاع مخرج JSON داخل `arguments`** | استثناء `JSONDecodeError` ينهي عملية الوكيل | تمرير نص `arguments` المبتور مباشرة إلى `json.loads()` دون تغليف | التقاط `JSONDecodeError` وإرجاع `ToolResult(is_error=True, error_code="MALFORMED_JSON")` ليعيد النموذج التوليد |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/tool_calling_dispatcher.py`](examples/tool_calling_dispatcher.py) عبر مسار `httpx` الفعلي بوضعين واضحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ مفتاح `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم متغيرات البيئة) ويرسل طلبات `OpenAI Responses API` حقيقية بمخطط أدوات `strict: true` و`parallel_tool_calls: true`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل ([`examples/fixtures/recorded_tool_calls_cassette.json`](examples/fixtures/recorded_tool_calls_cassette.json)) عبر `respx` فوق `httpx` للتحقق الحتمي من الاستدعاء المتوازي (`3` أدوات في دورة واحدة) والتصحيح الذاتي عبر عدة دورات دون اتصال شبكي.

```bash
# تشغيل الموزع والسيناريوهات المسجلة عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/tool_calling_dispatcher.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_tool_calling_checkpoint.py
```

### توزيع الوقت المقترح (120 دقيقة)

1. **القراءة والقرارات المعمارية (25 دقيقة):** استيعاب قواعد `strict: true` التكرارية، والفرق بين `OpenAI Responses API` و`Anthropic tool_use`، ومتى تفضل `JSON Tool Calling` على `CodeAct`.
2. **البناء والتشغيل في Colab (45 دقيقة):** تنفيذ [`notebook.ipynb`](notebook.ipynb) لفحص تصدير المخططين، والاستدعاء المتوازي لثلاث أدوات في دورة واحدة، وتتبع `call_id`.
3. **كسر وتشخيص الأخطاء (20 دقيقة):** اختبار فخ `bool` كعدد صحيح، والحقول الزائدة، والأدوات غير المسجلة، ومراقبة التصحيح الذاتي عبر شريط VCR.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [OpenAI API — Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling) — الدليل الرسمي لتعريف الأدوات والاستدعاء المتوازي وربط `function_call_output`.
- [OpenAI API — Structured Outputs Guide](https://developers.openai.com/api/docs/guides/structured-outputs) — مواصفة قواعد `strict: true` (`additionalProperties: false`، و`required`، وتجريد `$ref`).
- [Claude Docs — Tool Use Overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — التوثيق الرسمي لصيغة `input_schema` وكتل `tool_result` مع وسم `is_error`.
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إرشادات تصميم واجهات أدوات واضحة (`ACI`) ومتى تكفي التدفقات الحتمية.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — نماذج التحقق الصارمة (`ConfigDict`، و`StrictInt`، ومولّد `model_json_schema`).
- [HTTPX Documentation](https://www.python-httpx.org/) — العميل الحديث لطلبات HTTP المتزامنة وغير المتزامنة في بايثون.
- [Hugging Face smolagents — Introduction to Agents (CodeAct)](https://huggingface.co/docs/smolagents/en/conceptual_guides/intro_agents) — مدخل مقارن لنمط الوكلاء المعتمدين على كتابة الشيفرة (`CodeAct`) كتمهيد للمحطة `07b`.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — أساسيات طلبات HTTP وتبادل حمولات JSON في واجهات البرمجة.
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — كيف تتطور أدوات الدوال المحلية لاحقاً إلى خوادم MCP معيارية.

[المحطة السابقة: سير العمل الوكيلي المركب](../01b-composable-agentic-workflows/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات البرمجة ومخططات JSON للأدوات](../03-apis-and-json-schemas/README.md)
