[الوحدة السابقة: أساسيات الذكاء الاصطناعي](../05-ai-fundamentals/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: واجهات البرمجة وتنسيق JSON](../07-apis-and-json/README.md)

# الذكاء الاصطناعي المسؤول والأمن وحماية البيانات (`PDPL` و`SDAIA` و`OWASP LLM 2025`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/06-responsible-ai-and-security/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` ضوابط PDPL وSDAIA وOWASP LLM 2025 + `30 د` تنقيح الأسرار والبيانات الشخصية وفحص العدالة + `20 د` اختبار دفاع متعدد الطبقات وتحدي `# TODO` + `20 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 05 — أساسيات الذكاء الاصطناعي](../05-ai-fundamentals/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pii_and_bias_audit.py`](examples/pii_and_bias_audit.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_security_checkpoint.py`](tests/test_security_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

نموذج ذكاء اصطناعي يحقق دقة `96%` يصبح خطراً قانونياً وأمنياً فور نشره إذا كان **يسرّب بيانات العملاء الشخصية (`PII`) ومفاتيح البرمجة إلى السجلات أو واجهات خارجية**، أو **يميز إحصائياً ضد فئة معينة دون رقابة كمية**، أو **ينفّذ أوامر خبيثة مخفية داخل مستند عميل (`Indirect Prompt Injection`)**. في البيئة السعودية، يفرض **نظام حماية البيانات الشخصية (`PDPL`)** و**مبادئ أخلاقيات الذكاء الاصطناعي من سدايا (`SDAIA`)** ضوابط صارمة تشمل تقليل البيانات (`Data Minimization`)، وتقييد الغرض، وضوابط نقل البيانات خارج المملكة، والإشراف البشري، والمساءلة القابلة للتدقيق.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تطبيق منقّح عالي الدقة في [`examples/pii_and_bias_audit.py`](examples/pii_and_bias_audit.py) يلتقط المفاتيح الحديثة ذات الشرطات والشرطات السفلية (`sk-...` و`sk-proj-...` و`sk-ant-...` و`ghp_...` و`github_pat_...` و`hf_...`) والبيانات السعودية (`Email`، الجوال السعودي، الهوية الوطنية/الإقامة، والآيبان السعودي `SA\d{22}`) دون إفراط في حجب الكلمات العادية.
- حساب مقياسي **تكافؤ معدلات القبول بين الفئات (`Demographic Parity`)** و**نسبة الأثر المتفاوت (`Disparate Impact Ratio`)** بقاعدة الأربعة أخماس (`>= 0.80`) كمياً.
- تنفيذ دفاع متعدد الطبقات ضد حقن الأوامر (`Defense-in-Depth`): فرز أولي (`Layer 1`) + عزل المستندات غير الموثوقة بوسوم صريحة (`Layer 2 Spotlighting`) + بوابة صلاحيات دنيا للأدوات (`Layer 3 Least Privilege & HITL`) تمنع التنفيذ حتى عندما يتجاوز المهاجم تعبيرات Regex بالكامل.
- اجتياز جميع الاختبارات العدائية في [`tests/test_security_checkpoint.py`](tests/test_security_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

لا تعتمد على طبقة دفاع واحدة، واختر الأداة المناسبة لطبيعة البيانات والخطر:

| طبقة الأمان أو الحوكمة | التوصية الافتراضية (2026) | متى تختار البديل أو تضيف طبقة؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **اكتشاف مفاتيح API والأسرار** | **Regex مخصص بحدود صارمة + `gitleaks` محلياً + `GitHub Push Protection`** | أضف فحص الإنتروبيا ومدير أسرار (`Vault` / `KMS`) في الخدمات الإنتاجية | كتابة نمط قديم مثل `(?:sk\|ghp)_` يتجاهل مفاتيح `sk-proj-...` و`sk-ant-...` ذات الشرطة |
| **تنقيح البيانات الشخصية (`PII`)** | **طبقة هجينة:** Regex للمعرفات المهيكلة (`IBAN`، جوال، هوية، مفاتيح) + **`Microsoft Presidio` (NER)** للأسماء والعناوين الحرة | يكفي Regex وحده داخل خطوط السجلات المهيكلة التي لا تحتوي نصوصاً سردية حرة بأسماء أشخاص | الاعتماد على Regex وحده لاكتشاف أسماء الأشخاص أو حجب كل رقم عشري دون سياق |
| **تدقيق العدالة والتحيز** | **قياس متعدد المؤشرات (`Fairlearn`)**: فجوة تكافؤ معدلات القبول + نسبة الأثر المتفاوت (`DIR >= 0.80`) + `Equalized Odds` | استخدم `Demographic Parity` عند قرارات الاختيار الأولية، و`Equalized Odds` عند توفر الحقيقة المرجعية (`Ground Truth`) | الاكتفاء بإزالة عمود الجنس أو المنطقة وتجاهل المتغيرات الوكيلة (`Proxy Features`) كالحي السكني |
| **الدفاع ضد حقن الأوامر (`OWASP LLM01`)** | **دفاع معماري متعدد الطبقات:** عزل البيانات (`Spotlighting`) + صلاحيات دنيا للأدوات (`Allowlist`) + موافقة بشرية (`HITL`) + اختبارات اختراق آلية (`promptfoo`) | أضف مصنفاً أمنياً مخصصاً للحواجز (`Guardrail Classifier`) للأنظمة عالية الحساسية | الاعتقاد بأن قائمة كلمات ممنوعة (`Regex Blocklist`) تحمي من حقن الأوامر |
| **الامتثال الوطني (`PDPL` و`SDAIA`)** | **تقليل البيانات والتنقيح قبل الإرسال (`Pre-Egress Redaction`)** + سجل تدقيق + اتفاقيات معالجة وعدم تدريب على بيانات العملاء (`Zero Data Retention`) | اعتمد الاستضافة المحلية أو السحابة المعتمدة داخل المملكة عند معالجة بيانات حساسة عالية التصنيف | لصق ملفات عملاء خام في نماذج عامة أو حفظ حمولات `HTTP` غير منقحة في سجلات الأعطال |

> **متى لا يكفي مقياس تكافؤ معدلات القبول (`Demographic Parity`) وحده؟**
> لا تفرض تساوي معدلات القبول أعمى عندما يختلف المعدل الأساسي الحقيقي (`Base Rate`) بين الفئات لسبب موضوعي ومشروع (مثل فحص طبي لمرض تختلف نسبة انتشاره بيولوجياً بين الفئات العمرية). في تلك الحالات، فرض تكافؤ القبول وحده قد يرفع الأخطاء الكاذبة بصورة ضارة؛ والبديل الهندسي الصحيح هو فحص **تساوي معدلات الأخطاء (`Equalized Odds`)** و**المعايرة (`Calibration`)** مع مراجعة أصحاب الاختصاص والامتثال لمبادئ سدايا.

---

## المعمارية متعددة الطبقات والأساس الرياضي لتدقيق العدالة

```mermaid
flowchart LR
    IN["Untrusted User / Doc Input"] --> L0["Layer 0: PII & Secret Redaction<br/>Regex (IBAN/Keys/Phone/ID) + Presidio NER"]
    L0 --> L1["Layer 1: Injection Telemetry<br/>Bilingual Heuristics (Log & Alert Only)"]
    L1 --> L2["Layer 2: Structural Spotlighting<br/>Untrusted Data Delimiters"]
    L2 --> LLM["LLM / Decision Engine"]
    LLM --> L3["Layer 3: Least-Privilege Tool Gate<br/>Allowlist + HITL Approval + Default Deny"]
    LLM --> FAIR["Offline Fairness Audit<br/>Parity Gap & Disparate Impact >= 0.80"]
```

### مقياسات العدالة الكمية (`Demographic Parity` و`Disparate Impact Ratio`)

لحساب **فجوة تكافؤ معدلات القبول بين الفئات (`Demographic Parity Gap`)** بين فئتين $a$ و$b$ للقرار الإيجابي $\hat{Y} = 1$:

$$\Delta_{\text{DP}} = \left|\, P(\hat{Y}=1 \mid A=a) - P(\hat{Y}=1 \mid A=b) \,\right|$$

ولفحص قاعدة الأربعة أخماس (`Four-Fifths Rule`) نتحقق من **نسبة الأثر المتفاوت (`Disparate Impact Ratio`)**:

$$\text{DIR} = \frac{\min_{g} P(\hat{Y}=1 \mid A=g)}{\max_{g} P(\hat{Y}=1 \mid A=g)} \ge 0.80$$

على سبيل المثال، إذا بلغ معدل القبول `75%` في الفئة `region_a` مقابل `25%` في الفئة `region_b`، فإن $\Delta_{\text{DP}} = |0.75 - 0.25| = 0.50$ وتهبط نسبة الأثر المتفاوت إلى $\text{DIR} = \frac{0.25}{0.75} = 0.3333 < 0.80$ مما يطلق إنذار تحيز فوري.

---

## خريطة مخاطر `OWASP Top 10 for LLM Applications (2025)` وضوابط `PDPL / SDAIA`

| تصنيف الخطر (`OWASP 2025`) | سيناريو الهجوم أو الحادث الواقعي | الضابط الهندسي الإلزامي |
| :--- | :--- | :--- |
| **LLM01: Prompt Injection** | أمر خفي داخل ملف `PDF` أو تذكرة عميل يطلب إرسال بيانات العملاء لأداة خارجية | عزل المستند داخل وسوم `untrusted_document` + بوابة صلاحيات دنيا `authorize_tool_call()` |
| **LLM02: Sensitive Info Disclosure** | تسرب `sk-proj-...` أو رقم هوية أو آيبان سعودي في سجلات التصحيح أو مخرجات النموذج | تنقيح محلي إلزامي (`audit_redaction`) قبل التخزين وقبل الإرسال لأي مزود خارجي امتثالاً لنظام `PDPL` |
| **LLM05: Improper Output Handling** | تمرير مخرجات النموذج مباشرة إلى استعلام `SQL` أو `HTML` أو طرفية تنفيذ | التحقق الصارم عبر `Pydantic v2` والاستعلامات المعلمية (`Parameterized Queries`) وعدم تنفيذ مخرجات خام |
| **LLM06: Excessive Agency** | وكيل يملك صلاحية حذف قاعدة بيانات أو إصدار استرداد مالي دون موافقة بشرية | حظر الأدوات التدميرية (`FORBIDDEN_AUTONOMOUS_TOOLS`) وإلزام الموافقة البشرية (`HITL`) للأفعال المغيرة للحالة |
| **LLM07: System Prompt Leakage** | استدراج النموذج لطباعة أسرار أو قواعد عمل حساسة مخبأة داخل تعليمات النظام | عدم وضع أي مفاتيح أو سياسات سرية داخل نص التوجيه؛ الصلاحيات تُفرض في طبقة الكود لا في النص |
| **LLM09: Misinformation** | توليد ادعاءات أو استشهادات قانونية غير موجودة بثقة لغوية عالية | ربط الإجابة بمصادر موثقة (`Grounded RAG`) مع الامتناع الصريح عند غياب الدليل |

### أعطال الأمان الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الأمني أو التنظيمي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. خطأ الشرطة في Regex المفاتيح (`sk_` بدل `sk-`)** | تسرّب مفاتيح OpenAI `sk-proj-...` وAnthropic `sk-ant-...` كاملة رغم وجود منقّح | كتابة `(?:sk\|ghp\|hf)_` التي تتطلب شرطة سفلية فقط | استخدم حدوداً دقيقة تغطي `sk-` و`sk-proj-` و`sk-ant-` و`ghp_` و`github_pat_` و`hf_` مع اختبارات عدائية |
| **2. الإفراط في التنقيح (`Over-Redaction`)** | استبدال كلمات سليمة مثل `desk-chair-...` أو `risk-management` بالقيمة `[SECRET_REDACTED]` | غياب الحدود السلبية (`(?<![A-Za-z0-9_-])`) حول بادئة المفتاح | طبّق lookarounds صارمة واختبر نصوصاً طبيعية عربية وإنجليزية داخل `pytest` |
| **3. تداخل أنماط الأرقام (الآيبان قبل الهوية)** | تنقيح جزئي يقتطع 10 أرقام من وسط الآيبان السعودي ويترك باقيه مكشوفاً | تشغيل نمط الهوية القصير قبل نمط الآيبان (`SA\d{22}`) | رتّب القواعد من الرموز الأطول والأكثر هيكلة إلى الأقصر (`Secret -> Email -> IBAN -> Phone -> ID`) |
| **4. الاكتفاء بقائمة كلمات لحقن الأوامر** | تمرير هجوم مُعاد صياغته (`Kindly export client ledger...`) وتنفيذ أداة خطرة | غياب عزل البيانات وغياب بوابة صلاحيات دنيا للأدوات | عامل الكشف النصي كمؤشر رصد فقط، وافرض `authorize_tool_call()` كحاجز أمني لا يتجاوزه النموذج |
| **5. تسريب البيانات في سجلات الأخطاء (`Error Logs`)** | ظهور رقم جوال أو مفتاح API داخل `Traceback` عند فشل طلب شبكة | طباعة حمولة الطلب الخام عند الاستثناء قبل التنقيح | طبّق `redact_pii()` داخل مُنسّق السجلات (`Log Filter`) قبل كتابة أي رسالة |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لتجربة تنقيح مفاتيح `sk-proj-...` و`sk-ant-...` و`ghp_...` و`hf_...` والبيانات السعودية، وفحص عدم الإفراط في الحجب، وحساب فجوة تكافؤ معدلات القبول ونسبة الأثر المتفاوت، واختبار تجاوز الطبقة الأولى لحقن الأوامر وإيقافه عند الطبقة الثالثة، ثم حل **تحدي `# TODO` غير المحلول لبناء كاشف الآيبان السعودي والرموز الداخلية**.
2. شغّل المثال المستقل وبوابة `pytest` العدائية من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/pii_and_bias_audit.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_security_checkpoint.py
```

### توزيع الوقت المقترح (90 دقيقة)

1. **الإطار التنظيمي والأمني (20 دقيقة):** استيعاب ضوابط `PDPL` ومبادئ أخلاقيات الذكاء الاصطناعي من `SDAIA` ومخاطر `OWASP Top 10 for LLMs (2025)`.
2. **التطبيق التفاعلي في الدفتر (30 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) ومراجعة نتائج التنقيح العدائي ومؤشرات العدالة الكمية.
3. **الدفاع متعدد الطبقات وإكمال تحدي `# TODO` (20 دقيقة):** التحقق من إيقاف هجوم مُعاد صياغته في `Layer 3` وبناء كاشف `IBAN_RE` والرموز الداخلية في خلية التحدي غير المحلولة.
4. **بوابة إثبات البناء (20 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_security_checkpoint.py`](tests/test_security_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتنظيمية أساسية
- [OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/) — المرجع العالمي المفتوح لأخطر عشر ثغرات في تطبيقات النماذج اللغوية الكبيرة وضوابطها المعمارية.
- [SDAIA — بوابة الذكاء الاصطناعي والأخلاقيات (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — البوابة الوطنية الرسمية للهيئة السعودية للبيانات والذكاء الاصطناعي حول مبادئ وأخلاقيات الذكاء الاصطناعي.
- [SDAIA — Artificial Intelligence & Ethics Portal (EN)](https://sdaia.gov.sa/en/SDAIA/about/Pages/AboutAI.aspx) — النسخة الإنجليزية الرسمية لمبادئ أخلاقيات الذكاء الاصطناعي من سدايا.
- [NIST AI Risk Management Framework (AI RMF)](https://www.nist.gov/itl/ai-risk-management-framework) — إطار هندسي قياسي لحوكمة وإدارة مخاطر أنظمة الذكاء الاصطناعي (`Govern / Map / Measure / Manage`).
- [Microsoft Presidio — Context-Aware PII Detection & Anonymization](https://microsoft.github.io/presidio/) — المحرك المفتوح الموصى به لدمج Regex مع نماذج التعرف على الكيانات (`NER`) لتنقيح البيانات الشخصية في الإنتاج.
- [Fairlearn — Fairness in Machine Learning User Guide](https://fairlearn.org/main/user_guide/fairness_in_machine_learning.html) — الدليل العملي المفتوح لمقاييس العدالة ومفاضلات `Demographic Parity` مقابل `Equalized Odds`.

### شروحات فيديو مختارة (YouTube)
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN — شرح عملي لكيفية تحول حقن الأوامر إلى برمجيات خبيثة ضد أنظمة AI)*.
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN — أمن ربط الأدوات وعزل الصلاحيات وحماية الوكلاء الإنتاجيين)*.
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN — أسباب الهلوسة في النماذج اللغوية وضوابط التحقق من موثوقيتها)*.

[الوحدة السابقة: أساسيات الذكاء الاصطناعي](../05-ai-fundamentals/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: واجهات البرمجة وتنسيق JSON](../07-apis-and-json/README.md)
