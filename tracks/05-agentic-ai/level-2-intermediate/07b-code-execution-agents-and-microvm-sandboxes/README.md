[المحطة السابقة: بروتوكول سياق النموذج MCP](../07-mcp-concepts-and-servers/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الذاكرة والاسترجاع](../08-memory-and-retrieval/README.md)

# المحطة 07b — وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة (`Code-Execution Agents & MicroVM Sandboxes`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/07b-code-execution-agents-and-microvm-sandboxes/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` مفاهيم CodeAct وطبقات العزل الثلاث + `50 د` تشغيل `smolagents.CodeAgent` ومقارنة JSON في Colab + `40 د` اختبار AST و`SubprocessSandboxRunner` وDocker/microVM + `30 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | [بروتوكول سياق النموذج MCP (`07-mcp-concepts-and-servers`)](../07-mcp-concepts-and-servers/README.md) |
| **الحزم الفعلية** | `smolagents>=1.20`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/codeact_sandbox_lab.py`](examples/codeact_sandbox_lab.py) · [`examples/fixtures/recorded_codeact_cassette.json`](examples/fixtures/recorded_codeact_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_codeact_sandbox_checkpoint.py`](tests/test_codeact_sandbox_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

عندما يحتاج وكيل تشغيل سعودي إلى جلب فواتير ثلاث مناطق (`riyadh` و`jeddah` و`dammam`)، وتحويل فواتير الدولار إلى الريال السعودي عبر سعر الصرف، وحساب متوسط زمن الاستجابة، والتحقق من خرق اتفاقية مستوى الخدمة (`SLA`)، يضطر وكيل استدعاء الأدوات التقليدي بصيغة JSON (`ToolCallingAgent`) إلى استهلاك `6` دورات استنتاج متسلسلة ذهاباً وإياباً؛ مما يضاعف الكمون واستهلاك الرموز ويزيد أخطاء الحساب الذهني للنموذج.

في المقابل يعبّر **وكيل تنفيذ الشيفرة (`CodeAct` / `smolagents.CodeAgent`)** عن أفعاله مباشرة بشيفرة بايثون قابلة للتنفيذ تضم حلقات `for` ومتغيرات ونداءات أدوات متتالية في دورة نموذج واحدة أو دورتين؛ لكن تنفيذ شيفرة يولّدها نموذج لغوي داخل عملية الخادم الرئيسية يُعد ثغرة تنفيذ شيفرة عشوائية (`RCE`) كاملة ما لم يُحَط بمنظومة **دفاع متعدد الطبقات (`Defense-in-Depth Sandboxing`)**:

1. **الطبقة الأولى — فحص شجرة التركيب (`AST`) + `smolagents.LocalPythonExecutor`:** منع استيراد `os` و`subprocess` و`socket` ومنع `open()` و`eval()` وخصائص `__subclasses__` قبل وبعد التحليل النحوي مع السماح فقط بوحدات رياضية مصرح بها (`math` و`statistics`).
2. **الطبقة الثانية — عملية فرعية معزولة (`SubprocessSandboxRunner`):** عزل التنفيذ داخل عملية بايثون منفصلة بالراية `-I` وبيئة ممسوحة بالكامل (`env={}`) لمنع تسرب أي أسرار مضيفة (`OPENAI_API_KEY` أو `DUMMY_HOST_SECRET`) مع مهلة زمنية حقيقية (`timeout`) وحدود `RLIMIT_CPU` و`RLIMIT_AS`.
3. **الطبقة الثالثة — عزل الإنتاج (Docker مقوّى / Pyodide WASM / Firecracker & E2B microVMs):** فرض عزل النواة والشبكة ونظام الملفات للقراءة فقط عند تشغيل شيفرة غير موثوقة لعدة مستأجرين (`Multi-Tenant`).

### مصفوفة الدفاع متعدد الطبقات (`3-Layer Defense-in-Depth`)

| الطبقة | الآلية الهندسية | ما الذي تحمي منه؟ | القيد الأمني الجوهري |
| :--- | :--- | :--- | :--- |
| **الطبقة 1: `AST` + `LocalPythonExecutor`** | قائمة بيضاء للاستيرادات ومنع الدوال الخطرة والهروب عبر `dunder` | الأخطاء العرضية ومحاولات استدعاء `os`/`subprocess`/`open` المباشرة | تشترك في العملية والنواة نفسها مع المضيف؛ لا تكفي وحدها لشيفرة غير موثوقة |
| **الطبقة 2: `SubprocessSandboxRunner`** | `subprocess.run([sys.executable, "-I", "-c", ...], env={}, timeout=...)` + `RLIMIT` | استهلاك الذاكرة/المعالج والحلقات اللانهائية وتسرب متغيرات بيئة المضيف | لا تعزل الشبكة أو نظام الملفات على مستوى النواة بالكامل |
| **الطبقة 3: `Hardened Docker` / `Pyodide` / `microVM`** | حاويات بلا شبكة (`--network=none` و`--read-only` و`--cap-drop=ALL`) أو WASM أو نواة KVM مستقلة (`Firecracker`/`E2B`) | هجمات اختراق النواة وحقن الأوامر وتسريب البيانات بين المستأجرين | زمن إقلاع بارد أعلى قليلاً (`150ms–250ms`) وكلفة تشغيلية إضافية |

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة التصميم | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **نمط تنفيذ الأفعال** | **`smolagents.CodeAgent` (`CodeAct`)** لمهام التجميع والحسابات والحلقات متعددة الأدوات | استدعاء أدوات JSON الصارم (`strict: true`) لعمليات CRUD البسيطة وعالية الحساسية | جعل النموذج يحسب مجاميع مالية أو حلقات طويلة نصياً بلا مفسّر |
| **بيئة العزل لعدة مستأجرين** | **Firecracker microVMs / E2B** بنواة ضيف مستقلة لكل جلسة | **Pyodide (WASM)** عند تنفيذ شيفرة تحليلية داخل متصفح المستخدم أو عامل حافة بلا امتدادات C | تشغيل `exec()` أو `LocalPythonExecutor` وحده لشيفرة مستخدمين خارجيين |
| **بيئة العزل الداخلية** | **Hardened Docker** (`--network=none`، `--read-only`، `--cap-drop=ALL`، `--pids-limit=64`، `--user=65534:65534`) | `SubprocessSandboxRunner` ببيئة `env={}` ومهلة حقيقية في الاختبارات الداخلية السريعة | تشغيل حاويات `Docker` بامتيازات `root` أو بوصول شبكي مفتوح نحو `169.254.169.254` |
| **اختبار وكلاء الشيفرة** | `DualModeCodeActModel` فوق `httpx` مع شريط `respx` VCR واختبارات هجوم عزل حقيقية | تقييم حي مقيد التكلفة على عينة ليلية داخل `E2B` | الاكتفاء باختبارات المسار السعيد دون اختبار تسرب `env` ومهلة الحلقات اللانهائية |

> **متى لا تستخدم وكلاء تنفيذ الشيفرة (`CodeAct`)؟ (`When NOT to Use`)**
> لا تستخدم `CodeAct` في العمليات البسيطة التي تتطلب استدعاء أداة واحدة أو أداتين ثابتتين بمخطط صارم (مثل استعلام رصيد أو حجز تذكرة)، ولا تستخدمه مطلقاً إذا لم تكن البنية التحتية جاهزة لتوفير صندوق عزل حقيقي (`Hardened Docker` أو `Pyodide WASM` أو `Firecracker/E2B microVM`). كذلك تجنّب `CodeAct` في المعاملات المالية والصحية الخاضعة للتدقيق الصارم حين تحتاج كل خطوة إلى موافقة مخطط JSON ثابت وقابل للتحقق قبل التنفيذ.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart TD
    U["هدف المستخدم: تجميع فواتير 3 مناطق + SLA"] --> M["DualModeCodeActModel (httpx / respx VCR)<br/>يولّد كتلة Python واحدة داخل smolagents.CodeAgent"]
    M --> L1{"الطبقة 1: فحص AST<br/>+ LocalPythonExecutor"}
    L1 -- "مخالف (os / subprocess / open)" --> B1["SandboxPolicyViolation / InterpreterError"]
    L1 -- "صالح (math / statistics + أدوات مصرح بها)" --> L2{"الطبقة 2: SubprocessSandboxRunner<br/>(-I + env={} + timeout + RLIMIT)"}
    L2 -- "تجاوز المهلة / خطأ" --> B2["status=timeout / runtime_error"]
    L2 -- "بيئة الإنتاج متعدد المستأجرين" --> L3["الطبقة 3: Hardened Docker / Pyodide WASM /<br/>Firecracker & E2B microVM"]
    L3 --> OUT["نتيجة مهيكلة final_answer() في دورة أو دورتين"]
```

### كفاءة دورات الاستنتاج: `JSON Tool Calling` مقابل `CodeAct`

في مهام التجميع التي تتطلب $k$ أنواع أدوات و$n_i$ استدعاءات متتابعة لكل أداة، يحتاج استدعاء الأدوات المتسلسل بصيغة JSON إلى دورة استنتاج لكل استدعاء بالإضافة إلى دورة التلخيص النهائية؛ بينما يضغط **`CodeAct`** الحلقات والحسابات الوسيطة داخل كتلة شيفرة واحدة أو بضع دورات لوغاريتمية:

$$T_{\text{JSON}} = 1 + \sum_{i=1}^{k} n_i \quad \text{vs.} \quad T_{\text{CodeAct}} \approx 1 + \lceil \log_b k \rceil$$

وفي تجربة تجميع فواتير المناطق السعودية الثلاث (`3` استدعاءات فواتير + `1` استدعاء صرف عملة + `1` فحص `SLA` + `1` تلخيص نهائي)، ينخفض عدد دورات النموذج من $T_{\text{JSON}} = 6$ دورات إلى $T_{\text{CodeAct}} = 1$ دورة فعلية بنسبة خفض تبلغ:

$$\Delta T = \frac{T_{\text{JSON}} - T_{\text{CodeAct}}}{T_{\text{JSON}}} \times 100\% = \frac{6 - 1}{6} \times 100\% = 83.33\%$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب مفاتيح الخادم عبر `os.environ`** | شيفرة مولّدة تطبع `OPENAI_API_KEY` أو مفاتيح قاعدة البيانات | توريث متغيرات بيئة العملية الأم إلى `subprocess.run` افتراضياً | تمرير `env={}` صراحة وتشغيل بايثون بالراية المعزولة `-I` وفصل أسرار الأدوات خارج الصندوق |
| **2. تعليق العامل للأبد بحلقة `while True`** | نفاد خيوط الخادم (`Worker Starvation`) وارتفاع المعالج إلى `100%` | تنفيذ شيفرة النموذج دون مهلة جدارية (`timeout`) أو حدود `RLIMIT_CPU` | فرض `timeout` صارم في `SubprocessSandboxRunner` وحدود `--cpus` و`--pids-limit` في الحاوية |
| **3. الهروب من `AST` عبر خصائص `dunder`** | تنفيذ `().__class__.__bases__[0].__subclasses__()` لاسترجاع دوال النظام | الاكتفاء بحظر `import os` دون حظر خصائص التأمل الذاتي في بايثون | حظر `FORBIDDEN_DUNDER_ATTRS` في الطبقة 1 وعدم الاعتماد على AST وحده دون عزل `microVM` |
| **4. هجوم `SSRF` نحو بيانات السحابة الداخلية** | محاولة الشيفرة الاتصال بعنوان `IMDS` (`169.254.169.254`) لسرقة بيانات الهوية | تشغيل حاوية Docker بالشبكة الافتراضية `bridge` المفتوحة | فرض `--network=none` و`--read-only` و`--cap-drop=ALL` في `DockerSandboxConfig` |
| **5. قنبلة عمليات (`Fork Bomb`) أو استنزاف القرص** | توقف العقدة المضيفة بالكامل عند توليد آلاف العمليات أو ملفات ضخمة | غياب سقوف `pids` والذاكرة وحجم القرص المؤقت | تقييد `--pids-limit=64` و`--memory=256m` و`--tmpfs=/tmp:rw,noexec,nosuid,size=32m` |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يطبّق [`examples/codeact_sandbox_lab.py`](examples/codeact_sandbox_lab.py) وكيلاً حقيقياً عبر `smolagents.CodeAgent` ونموذج `DualModeCodeActModel(smolagents.Model)` ثنائي الوضع:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم متغيرات البيئة) ويستدعي `OpenAI Chat Completions` عبر `httpx`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط [`examples/fixtures/recorded_codeact_cassette.json`](examples/fixtures/recorded_codeact_cassette.json) عبر `respx` لإثبات تنفيذ `smolagents.CodeAgent` الحقيقي ومقارنة عدد الدورات ثم اختبار طبقات العزل الثلاث دون اتصال شبكي.

```bash
# تشغيل مختبر CodeAct وطبقات العزل الثلاث عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/codeact_sandbox_lab.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_codeact_sandbox_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **المفاهيم وتصميم العزل (30 دقيقة):** مقارنة معمارية `CodeAct` باستدعاء JSON وفهم حدود كل طبقة من طبقات الدفاع الثلاث.
2. **التشغيل العملي لوكيل `smolagents.CodeAgent` (50 دقيقة):** تنفيذ [`notebook.ipynb`](notebook.ipynb) والتحقق من تجميع الفواتير بالريال السعودي وخفض الدورات بنسبة `83.3%`.
3. **كسر واختبار صناديق العزل (40 دقيقة):** تجربة حظر `os`/`subprocess`/`socket`/`open` في الطبقة 1، وتجربة إخفاء الأسرار والمهلة الزمنية في الطبقة 2، وفحص رايات `Docker` و`microVM` في الطبقة 3.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Hugging Face `smolagents` — Documentation](https://huggingface.co/docs/smolagents/index) — التوثيق الرسمي لإطار وكلاء تنفيذ الشيفرة `smolagents`.
- [Hugging Face `smolagents` — Intro to Code Agents (`CodeAct`)](https://huggingface.co/docs/smolagents/en/conceptual_guides/intro_agents) — شرح مفصل لأسباب تفوق `CodeAgent` على وكلاء JSON في المهام المركبة.
- [Hugging Face `smolagents` — Secure Code Execution Tutorial](https://huggingface.co/docs/smolagents/en/tutorials/secure_code_execution) — دليل التنفيذ الآمن للشيفرة والعزل عبر `LocalPythonExecutor` و`Docker` و`E2B`.
- [ICML 2024 Paper — Executable Code Actions Elicit Better LLM Agents (`CodeAct`)](https://arxiv.org/abs/2402.01030) — الورقة البحثية المؤسِّسة لنمط `CodeAct` وقياس كفاءة الدورات ومعدل النجاح.
- [Docker Engine — Security & Hardening](https://docs.docker.com/engine/security/) — المرجع الرسمي لتقوية الحاويات (`--cap-drop=ALL` و`--read-only` وعزل الشبكة).
- [Pyodide — Python in WebAssembly](https://pyodide.org/en/stable/) — تشغيل بايثون داخل صندوق رمل WebAssembly في المتصفح وعمال الحافة.
- [E2B — Secure Sandboxes for AI Agents](https://docs.e2b.dev) — صناديق عزل سحابية مبنية على `microVMs` لتنفيذ شيفرة الوكلاء غير الموثوقة.
- [AWS Firecracker — microVM Architecture](https://firecracker-microvm.github.io/) — معمارية العزل العتادي الخفيف عبر `KVM` بوقت إقلاع دون `200ms`.
- [Python Documentation — `subprocess` Management & Security](https://docs.python.org/3/library/subprocess.html) — الاعتبارات الأمنية لتشغيل العمليات الفرعية ومهل التنفيذ وتنظيف البيئة.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — مبادئ أمان الأدوات وعزل التنفيذ وحماية حدود الوكيل الإنتاجي.
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — كيف يتحول حقن التوجيهات إلى تنفيذ شيفرة خبيثة ولماذا نحتاج العزل متعدد الطبقات.

[المحطة السابقة: بروتوكول سياق النموذج MCP](../07-mcp-concepts-and-servers/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الذاكرة والاسترجاع](../08-memory-and-retrieval/README.md)
