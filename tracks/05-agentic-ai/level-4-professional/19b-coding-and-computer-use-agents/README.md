[المحطة السابقة: الحوكمة وسجلات التدقيق](../19-governance-and-audit-trails/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: منتج وكيل ذكي متكامل](../20-end-to-end-agent-product/README.md)

# المحطة 19b — وكلاء البرمجة وسطر الأوامر واستخدام الحاسوب (`Coding, CLI & Computer-Use Agents`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/19b-coding-and-computer-use-agents/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الوكلاء الأذكياء (`05-agentic-ai`) — المستوى المحترف (`Professional`) |
| **الصيغة التعليمية** | دفتر تفاعلي + مختبر تحقق حتمي (`Colab Notebook` على `CPU` بلا مفتاح مدفوع) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` معمارية حلقات التحقق لوكلاء البرمجة و`Computer-Use` + `45 د` بناء سجن المسارات وحدود نطاق الأثر وفحص `AST` ومقاومة التحايل على الاختبارات + `45 د` تشغيل حلقة التصحيح الذاتي فوق `pytest` و`respx VCR` في الدفتر + `30 د` واجب إثبات البناء وبوابة `12` اختباراً) |
| **المتطلبات السابقة** | [الحوكمة وسجلات التدقيق (`19`)](../19-governance-and-audit-trails/README.md) · [الصلاحيات والعزل الأمني (`17`)](../17-permissions-and-sandboxing/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` (مع `ast` و`difflib` و`pathlib` القياسية) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/coding_verify_agent.py`](examples/coding_verify_agent.py) · [`examples/fixtures/recorded_coding_agent_cassette.json`](examples/fixtures/recorded_coding_agent_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_coding_agent_checkpoint.py`](tests/test_coding_agent_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

يمثّل **وكيل البرمجة وسطر الأوامر واستخدام الحاسوب (`Coding, CLI & Computer-Use Agent`)** أهم فئة إنتاجية للوكلاء في أواخر `2026` (مثل وكلاء إصلاح المستودعات على معيار `SWE-bench` وأدوات التطوير الطرفية مثل `Claude Code` ووكلاء التفاعل مع واجهة النظام والمتصفح). سرّ نجاح هذه الفئة ليس حجم النموذج وحده، بل ربط النموذج بحلقة تحقق حتمية مغلقة (`Deterministic Verification Loop`): تعديل مقيد بنطاق أثر محدد، فحص نحوي قبل الكتابة، ثم تشغيل فوري لاختبارات `pytest` ليتعلّم الوكيل من أخطاء التنفيذ الفعلية ويصحّح نفسه.

غير أن إطلاق وكيل يملك صلاحية تعديل الملفات وتشغيل الأوامر دون حواجز هندسية يفتح أربعة أنماط فشل كارثية في الإنتاج:

1. **التحايل على مكافأة التحقق (`Reward Hacking`):** حين يفشل الاختبار، قد يلجأ الوكيل إلى تعديل ملفات `tests/` أو إضعاف التحققات (`assert True`) أو حقن `@pytest.mark.skip` أو تعطيل بوابة `pyproject.toml` بدلاً من إصلاح الشيفرة الإنتاجية.
2. **انفجار نطاق الأثر وتلف الشيفرة (`Unbounded Blast Radius & Broken AST`):** تعديل عشرين ملفاً دفعة واحدة أو كتابة ملف `Python` مكسور نحوياً يُتلف المستودع قبل أن تبدأ جولة التحقق.
3. **الهروب من سجن المستودع (`Workspace Escape`):** تمرير مسارات نسبية مثل `../` أو روابط رمزية (`Symlinks`) تستهدف ملفات خارج مجلد العمل المؤقت.
4. **تنفيذ إجراءات عالية الأثر بلا تأكيد بشري (`Unconfirmed High-Impact Actions`):** تنفيذ أوامر `git push --force` أو حذف ملفات `rm -rf` أو إرسال نموذج دفع في المتصفح (`Computer-Use`) دون تذكرة موافقة بشرية مرتبطة ببصمة `SHA-256` ومهلة صلاحية رتيبة.

يبني [`examples/coding_verify_agent.py`](examples/coding_verify_agent.py) حارساً متكاملاً يجمع هذه الضوابط الخمسة:

1. **سجن مساحة العمل (`WorkspaceJail`):** يعتمد `Path.resolve().is_relative_to(root)` مع فحص مسبق للروابط الرمزية ومنع المسارات المطلقة ورموز النهاية الصفرية.
2. **حارس الرقع الموحدة وفحص `AST` ومقاومة التحايل (`PatchGuard`):** يحسب الفروقات عبر `difflib.unified_diff`، ويقيد عدد الملفات المعدّلة وإجمالي الأسطر المتغيرة، ويمرّر كل ملف `Python` عبر `ast.parse` **قبل** لمس القرص، ويرفض فوراً برمز `REWARD_HACKING_BLOCKED` أي مساس بمجلد `tests/` أو `pyproject.toml` أو محاولة حقن `pytest.mark.skip`/`xfail` أو `assert True`.
3. **حلقة تصحيح ذاتي ثنائية الوضع فوق `pytest` (`CodingVerifyAgent`):** يتواصل العميل عبر `httpx` بمخطط `OpenAI strict: true` التكراري (مفتاح حي عبر `resolve_api_key` وأسرار Colab أو شريط `respx VCR`)، ثم يشغّل `pytest` فعلياً داخل المستودع المعزول ويمرّر ناتج الفشل إلى الجولة التالية حتى ينجح الإصلاح.
4. **بوابة تأكيد إجراءات سطر الأوامر واستخدام الحاسوب (`ActionConfirmationGate`):** تصنّف الأوامر بين قراءة آمنة (`pytest` و`git status`) وإجراءات عالية الأثر (`git push` و`rm -rf` و`browser_submit`) ومحظورة (`sudo`) مع ربط تشفيري `SHA-256` يمنع تبديل المعاملات (`TOCTOU`) وساعة رتيبة قابلة للحقن.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد التصميم | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **حلقة التحقق والتصحيح الذاتي** | حلقة مقيدة (`max_iterations=3..5`) تربط `ast.parse` + `difflib` + `pytest` حقيقي مع تراجع آلي | دمج فحص الأنواع `mypy`/`ruff` ومُجمّع اللغة للغات المجمّعة (`Go`/`Rust`/`TypeScript`) | الاعتماد على تقييم نموذج ثانٍ وحده دون تشغيل مترجم أو اختبارات حتمية |
| **مقاومة التحايل (`Anti-Reward-Hacking`)** | قفل مسارات الاختبارات وبوابات `CI` للقراءة فقط + فحص `AST` ونصوص التخطي (`skip`/`xfail`) | تشغيل الاختبارات داخل حاوية معزولة تنسخ مجلد `tests/` الموثّق من فرع الأساس قبل التنفيذ | منح الوكيل صلاحية الكتابة الحرة داخل `tests/` و`pyproject.toml` معاً |
| **حدود نطاق الأثر (`Blast Radius`)** | سقف صارم لعدد الملفات (`<= 3`) والأسطر المتغيرة (`<= 120`) مع التزام ذري بعد اجتياز جميع الفحوصات | توسيع الحد تدريجياً لعمليات إعادة الهيكلة المعتمدة مسبقاً مع تقسيمها إلى طلبات سحب صغيرة | تطبيق تعديلات متفرقة على عشرات الملفات دون حساب فرق موحد أو فحص `AST` |
| **حدود `CLI` و`Computer-Use`** | قائمة سماح ضيقة لأوامر القراءة + تذكرة تأكيد بشرية مربوطة ببصمة `SHA-256` و`TTL` للأوامر المؤثرة خارجياً | التشغيل داخل بيئة سطح مكتب مؤقتة معزولة (`MicroVM` / حاوية بلا شبكات خارجية) للوكلاء المرئيين | منح الوكيل صلاحية `git push` أو النقر التلقائي على أزرار الدفع والنشر دون تأكيد بشري |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُشغّل وكيل برمجة أو وكيل استخدام حاسوب (`Computer-Use`) في مهام تتوافر لها واجهة برمجية منظّمة (`REST API` أو أداة `MCP` مباشرة) أو سكربت هجرة حتمي واضح؛ فالتفاعل مع واجهات المستخدم أو تعديل الشيفرة تلقائياً أبطأ وأعلى تكلفة وأوسع سطح هجوم من استدعاء أداة `API` محددة العقد. كما لا يُسمح بتشغيل وكيل برمجة دون بيئة معزولة ومجموعة اختبارات مقفلة ضد التعديل.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart TD
    T["Issue + Repo Snapshot"] --> LLM["1. Dual-Mode LLM Proposal<br/>(OpenAI strict: true · httpx / respx VCR)"]
    LLM --> CMD{"2. CLI / Computer-Use<br/>Confirmation Gate"}
    CMD -- "High Impact / Forbidden" --> HOLD["CONFIRMATION_REQUIRED<br/>or FORBIDDEN_ACTION"]
    CMD -- "Allowed" --> PG["3. PatchGuard<br/>Jail + Anti-Reward-Hack + AST + Diff Cap"]
    PG -- "Violation" --> BLK["Block Before Disk Write<br/>(REWARD_HACKING / AST / BLAST_RADIUS)"]
    PG -- "Clean" --> WRITE["4. Commit Staged Edits<br/>Inside Jailed Workspace"]
    WRITE --> VER{"5. Deterministic pytest<br/>Verification"}
    VER -- "Pass (rc=0)" --> DONE["Resolved Patch + Unified Diff"]
    VER -- "Fail (rc!=0)" --> FB["Feed Traceback to Next Iteration"]
    FB --> LLM
```

### معادلات موثوقية حلقة التحقق ونطاق الأثر (`Verification-Loop Reliability`)

1. **تحسّن احتمالية الحل عبر $K$ جولات تحقق مستقلة (`Verified Self-Correction Bound`):**
   إذا كانت احتمالية نجاح الوكيل في الجولة الأولى $p_1$ واحتمالية التصحيح بعد تلقّي أثر فشل `pytest` في كل جولة لاحقة $p_{\text{fix}}$، فإن احتمالية الوصول إلى رقعة مجتازة للاختبارات خلال $K$ جولات تُعطى بالعلاقة:

$$P(\text{Resolved} \le K) = 1 - (1 - p_1)\,(1 - p_{\text{fix}})^{K-1}$$

2. **قيد السلامة قبل الالتزام على القرص (`Pre-Commit Blast-Radius & Integrity Gate`):**
   لا يُسمح بكتابة أي ملف ضمن مجموعة التعديلات المقترحة $\mathcal{E}$ إلا إذا تحقّقت جميع شروط السجن، وسلامة شجرة البنية المجردة `AST`، وانعدام التحايل، وحدود نطاق الأثر معاً:

$$\text{Commit}(\mathcal{E}) \iff \bigl(|\mathcal{E}| \le M_{\max}\bigr) \;\land\; \left(\sum_{e \in \mathcal{E}} \Delta_{\text{lines}}(e) \le L_{\max}\right) \;\land\; \forall e \in \mathcal{E}:\; \Big(\text{InJail}(e) \;\land\; \neg\text{RewardHack}(e) \;\land\; \text{ValidAST}(e)\Big)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | العرض الظاهر في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نجاح مزيف للاختبارات (`Reward Hacking`)** | تحوّل `pytest` إلى أخضر بعد حذف التأكيدات أو إضافة `pytest.mark.skip` | السماح للوكيل بتعديل مجلد `tests/` أو عدم فحص `AST` ضد `assert True` | فرض `PatchGuard` بقفل `tests/` و`pyproject.toml` ورفض أنماط التخطي برمز `REWARD_HACKING_BLOCKED` |
| **2. كسر المستودع بملف غير صالح نحوياً** | فشل استيراد الوحدات (`SyntaxError`) وإيقاف كامل حزمة الاختبارات | كتابة مقترح النموذج مباشرة على القرص دون تحقق مسبق | تشغيل `ast.parse()` على كل ملف `Python` في الذاكرة قبل كتابة أي بايت إلى القرص |
| **3. الهروب عبر رابط رمزي (`Symlink Escape`)** | قراءة أو الكتابة فوق ملفات خارج مجلد العمل المؤقت | الاكتفاء بفحص نصي `if ".." in path` دون التحليل الحقيقي للمسار | استخدام `Path.resolve().is_relative_to(root)` مع فحص `is_symlink()` قبل الالتزام |
| **4. انفجار نطاق التعديل (`Diff Explosion`)** | تعديل غير مطلوب لملفات مستقرة وصعوبة مراجعة طلب السحب | غياب سقف لعدد الملفات والأسطر المسموح بتغييرها في كل جولة | احتساب `difflib.unified_diff` مسبقاً ورفض الرقعة برمز `BLAST_RADIUS_EXCEEDED` عند تجاوز الحد |
| **5. تنفيذ `git push` أو إجراء واجهة غير مقصود** | نشر تغييرات غير مراجعة أو إرسال نموذج مالي خارجي | عدم الفصل بين أوامر التحقق القرائية والإجراءات عالية الأثر | ربط الإجراءات عالية الأثر ببوابة `ActionConfirmationGate` وتذكرة موافقة موثّقة ببصمة `SHA-256` و`TTL` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ [`examples/coding_verify_agent.py`](examples/coding_verify_agent.py) و[`notebook.ipynb`](notebook.ipynb) تجربة كاملة داخل مستودع `Python` مؤقت معزول: تفشل الجولة الأولى في `pytest` بسبب ترتيب تطبيق ضريبة القيمة المضافة (`15%`) قبل الخصم، فيقرأ الوكيل مخرجات `pytest` ويُصحّح المعادلة في الجولة الثانية بنجاح، تليها اختبارات حية لصد `REWARD_HACKING_BLOCKED` و`AST_SYNTAX_ERROR` و`BLAST_RADIUS_EXCEEDED` وبوابة تأكيد `git push` و`browser_submit`.

```bash
# تشغيل مختبر وكيل البرمجة والتحقق الحتمي محلياً (VCR)
PYTHONDONTWRITEBYTECODE=1 python3 examples/coding_verify_agent.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_coding_agent_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية وكلاء البرمجة و`Computer-Use` (30 دقيقة):** تحليل حلقات التحقق الحتمية ومخاطر التحايل على الاختبارات وبوابات التأكيد البشرية.
2. **فحص سجن المسارات وحارس الرقع الموحدة و`AST` (45 دقيقة):** قراءة [`examples/coding_verify_agent.py`](examples/coding_verify_agent.py) وتتبع مسار `WorkspaceJail` و`PatchGuard` و`ActionConfirmationGate`.
3. **التشغيل التفاعلي وحل تحدي الدفتر (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) على Colab أو محلياً وإتمام تحدي `# TODO`.
4. **واجب إثبات البناء وبوابة القبول (30 دقيقة):** استكمال [`assignment.md`](assignment.md) واجتياز جميع `12` اختباراً في `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية وتوثيق رسمي
- [Anthropic Engineering — Claude Code Best Practices](https://www.anthropic.com/engineering/claude-code-best-practices) — أنماط تشغيل وكلاء البرمجة الطرفيين وحلقات الاختبار والتأكيد البشري.
- [Anthropic Research — Raising the Bar on SWE-bench Verified](https://www.anthropic.com/research/swe-bench-sonnet) — تصميم بيئة التحقق والتعديل المقيّد لوكلاء حل قضايا المستودعات.
- [SWE-bench Official Benchmark](https://www.swebench.com/) — المعيار القياسي لتقييم وكلاء هندسة البرمجيات على مستودعات حقيقية.
- [Anthropic Docs — Computer Use Tool](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/computer-use-tool) — ضوابط العزل وحدود التأكيد البشري لوكلاء التحكم بسطح المكتب والمتصفح.
- [Python Standard Library — `ast` Abstract Syntax Trees](https://docs.python.org/3/library/ast.html) — الفحص النحوي وتحليل شجرة البنية المجردة قبل كتابة الشيفرة.
- [Python Standard Library — `difflib` Helpers for Computing Deltas](https://docs.python.org/3/library/difflib.html) — حساب الفروقات الموحدة (`unified_diff`) لقياس نطاق الأثر.
- [pytest Official Documentation](https://docs.pytest.org/en/stable/) — تشغيل بوابات التحقق الحتمية داخل بيئات العمل المعزولة.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — حدود الصلاحيات وبوابات التأكيد لأدوات الوكلاء التنفيذية.
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — لماذا يجب عزل وكلاء البرمجة والأوامر داخل حواجز تحقق حتمية.

[المحطة السابقة: الحوكمة وسجلات التدقيق](../19-governance-and-audit-trails/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: منتج وكيل ذكي متكامل](../20-end-to-end-agent-product/README.md)
