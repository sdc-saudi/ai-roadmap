[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقديم النماذج عبر REST و FastAPI](../03-rest-serving-and-fastapi/README.md)

# المحطة 01 — إشارات لينكس وتغليف `uv` وحزم بايثون (`Linux Signals and uv Packaging`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المبتدئ (`Beginner`) |
| **الصيغة** | معمل عملي (`Hands-on Lab`) — تشغيل مباشر على لينكس والطرفية دون دفتر سحابي |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` مفاهيم إشارات POSIX و`uv` و`PEP 440` + `35 د` تشخيص القرص والمنافذ والعمليات وإشارة `SIGTERM` + `30 د` تدقيق `pyproject.toml` و`PEP 735` وبصمات القفل + `30 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [بيئات التطوير](../../../../00-station-zero/01-development-environments/README.md) · [بايثون](../../../../00-station-zero/02-python/README.md) · [Git وGitHub](../../../../00-station-zero/03-git-and-github/README.md) · [واجهات البرمجة وJSON](../../../../00-station-zero/07-apis-and-json/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9`، `packaging>=24.0`، `pytest>=8.0` |
| **ملفات العمل** | [`examples/linux_uv_ops.py`](examples/linux_uv_ops.py) · [`examples/sample_service/pyproject.toml`](examples/sample_service/pyproject.toml) · [`examples/sample_service/uv_lock_manifest.json`](examples/sample_service/uv_lock_manifest.json) · [`assignment.md`](assignment.md) · [`tests/test_linux_uv_checkpoint.py`](tests/test_linux_uv_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تعمل معظم خدمات الاستدلال الإنتاجية على خوادم لينكس وحاويات سحابية تدير دورة حياة العمليات عبر إشارات نظام التشغيل (`POSIX Signals`) وتبني بيئاتها من ملفات اعتماديات محكمة. عندما تنهار عملية نشر لنموذج تعلّم آلي في الساعة الثالثة فجراً، يعود السبب في أغلب الأحيان إلى أحد ثلاثة عيوب هندسية قابلة للمنع:

1. **إنهاء قسري يقطع الطلبات الجارية (`Hard Kill Without Drain`):** عند إطلاق إصدار جديد أو تدوير العقدة يرسل المنسّق إشارة `SIGTERM` ثم ينتظر مهلة محددة قبل إرسال `SIGKILL`. إذا لم تلتقط الخدمة `SIGTERM` وتوقف استقبال الطلبات الجديدة وتصرف الطلبات الجارية بنظافة، فستتقطع تنبؤات المستخدمين بأخطاء `502 Bad Gateway` أو تتلف كتابات القرص.
2. **تعمية فشل أوامر النشر وتسريب الأسرار (`Silent Exit Masking & Env Leaks`):** كتابة سكربت تشغيل بلا `set -euo pipefail` أو إلحاق `|| true` بأمر اختبار حرج يجعل خط النشر يكمِل الترقية رغم فشل خطوة أساسية، بينما طباعة `env` كاملةً في سجلات البناء يسرّب المفاتيح والرموز السرية.
3. **انجراف الاعتماديات ومطبّات `PEP 440` وعجلات `CPU/CUDA`:** افتراض أن ترقيم حزم بايثون يتبع معيار `SemVer 2.0` الصارم يفشل فوراً أمام صيغ بايثون القياسية (`1!2.0.0`، `1.20.1.post1`، `2.0.0rc1`، `2.1.0.dev0`)، كما يؤدي ترك حزم التطوير داخل `[project].dependencies` أو عدم تثبيت فهارس `PyTorch` المخصصة (`pytorch-cpu` مقابل `pytorch-cu124`) إلى تضخم صورة الإنتاج بمئات الميجابايت من مكتبات `CUDA` غير المستخدمة.

المعمل العملي في [`examples/linux_uv_ops.py`](examples/linux_uv_ops.py) ينفّذ منظومة فحص وتحكم حقيقية دون أي محاكاة صورية:

1. **تشخيص حقيقي لنظام التشغيل:** قراءة سعة القرص الفعلية عبر `shutil.disk_usage`، حجب الأسرار التلقائي من متغيرات البيئة، فحص المنافذ عبر ربط مقبس شبكة فعلي `socket.bind(("127.0.0.1", 0))`، وتنفيذ أوامر حقيقية عبر `subprocess.run` مع تدقيق سكربتات `Bash`.
2. **متحكم إيقاف رشيق لإشارة `SIGTERM` (`GracefulShutdownController`):** يسجل معالج `signal.signal(signal.SIGTERM, ...)` حقيقياً، ويرفض الطلبات الجديدة باستثناء `ServiceDrainingError` بمجرد وصول `SIGTERM`، وينتظر تصريف الطلبات الجارية عبر `threading.Condition` دون أي `time.sleep` وهمي.
3. **مدقق `pyproject.toml` (`tomllib`) وبصمات `SHA-256` ومحلل `PEP 440`:** يفحص ملف [`examples/sample_service/pyproject.toml`](examples/sample_service/pyproject.toml) للتأكد من `hatchling.build`، ومجموعات الاعتماديات وفق `PEP 735` (`[dependency-groups]`)، وفهارس `[[tool.uv.index]]` الصريحة لعجلات `CPU/CUDA`، ويتحقق من سلامة الملفات مقابل [`examples/sample_service/uv_lock_manifest.json`](examples/sample_service/uv_lock_manifest.json)، ويحلل القيود عبر `packaging.version.Version` و`SpecifierSet`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إدارة الحزم والبيئة** | `uv` مع `pyproject.toml` و`hatchling` ومجموعات `PEP 735` (`[dependency-groups]`) وقفل `uv.lock` | `pixi` عند الحاجة لعزل مكتبات `C/C++` أو `CUDA` نظامية مع بايثون معاً | تثبيت الحزم بأمر `pip install` بلا سقف علوي أو الاعتماد على `pip freeze` الخام |
| **فصل عجلات `CPU` عن `CUDA`** | تعريف `[[tool.uv.index]]` بخيار `explicit = true` مع محددات `[tool.uv.sources]` حسب النظام | بناء صورتي حاوية منفصلتين من ملف قفل مشترك عند تعدد إصدارات `CUDA` | سحب حزمة `torch` الافتراضية بحجم يفوق `2 GB` داخل خدمة استدلال `CPU` |
| **تحليل الإصدارات والقيود** | مكتبة `packaging` القياسية (`Version` و`SpecifierSet` و`Requirement`) المتوافقة مع `PEP 440` | تشغيل `uv lock --check` داخل بوابة التكامل المستمر للتحقق الشامل من الشجرة | كتابة تعبير نمطي يدوي يحاكي `SemVer` ويخطئ في `post1` و`rc1` والحقبة `1!2.0` |
| **الإيقاف الرشيق للخدمة** | التقاط `SIGTERM` عبر `signal.signal`، رفض الطلبات الجديدة، وتصريف الطلبات الجارية قبل الخروج | استخدام `uvicorn` بوضع `exec` داخل الحاوية مع مهلة `--timeout-graceful-shutdown` | تشغيل الخادم داخل غلاف `sh -c` يمنع وصول `SIGTERM` إلى عملية بايثون (`PID 1`) |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تكتب حلقة التقاط إشارات `SIGTERM` يدوية فوق خوادم `ASGI` جاهزة مثل `uvicorn` أو `gunicorn` إذا لم تكن تدير مهام خلفية أو اتصالات مخصصة خارج دورة حياة الإطار؛ فالإطار يدير الإيقاف الرشيق وتصريف الاتصالات تلقائياً عبر `lifespan` و`--timeout-graceful-shutdown`. كذلك، لا تُعقّد إعداد `[[tool.uv.index]]` متعددة الفهارس لمشروع لا يستخدم حزم مسرّعات عتادية مثل `PyTorch` أو `JAX`، واكتفِ بفهرس `PyPI` القياسي مع قفل `uv.lock`.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    PRE["1. Pre-Flight OS Checks<br/>Disk · Env Mask · Socket Bind · Subprocess"] --> PKG["2. Packaging Gate<br/>tomllib + PEP 735 + uv Index + SHA-256"]
    PKG --> PEP["3. PEP 440 Resolver<br/>Epoch · Pre · Post · Dev Specifiers"]
    PEP --> RUN["4. Service Active<br/>Track In-Flight Requests"]
    RUN -- "POSIX SIGTERM" --> DRAIN["5. Graceful Drain<br/>Reject New -> Wait Condition -> Exit 0"]
```

### المعادلات الحاكمة للتشغيل والتصريف والترتيب

1. **ميزانية مهلة الإيقاف الرشيق (`Graceful Drain Bound`):**
   عندما يرسل المنسّق إشارة `SIGTERM` مع مهلة إنهاء قصوى $T_{\text{grace}}$ (افتراضياً $30\text{s}$ في `Kubernetes`)، يجب أن يلتزم زمن تصريف الطلبات الجارية بالإضافة إلى هامش أمان $\Delta_{\text{margin}}$ بالمتباينة التالية قبل وصول `SIGKILL`:

$$T_{\text{drain}} = \max_{i \in \mathcal{R}_{\text{inflight}}} t_{\text{rem}}(i) + T_{\text{flush}} \le T_{\text{grace}} - \Delta_{\text{margin}}$$

   حيث $t_{\text{rem}}(i)$ هو الزمن المتبقي للطلب الجاري $i$، و$T_{\text{flush}}$ زمن إغلاق الاتصالات والمقاييس بأمان.

2. **الترتيب المعياري لإصدارات `PEP 440` مقابل `SemVer`:**
   يمثل معيار `PEP 440` كل إصدار بصفته مجموعة مرتبة معجمياً تبدأ برقم الحقبة (`Epoch` $e$) قبل أرقام الإصدار $(r_1, r_2, \dots)$ ومراحل ما قبل الإصدار وما بعده:

$$v = \bigl(e,\; (r_1, r_2, \dots),\; \text{pre},\; \text{post},\; \text{dev}\bigr)$$

   ولذلك فإن أي إصدار يحمل حقبة أكبر مثل `1!2.0.0` يتفوق دائماً على إصدار تقويمي بحقبة افتراضية `0` مثل `2026.1.0` لأن $e_1 = 1 > e_0 = 0$، بينما يعجز تحليل `SemVer 2.0` عن قراءة رمز `!` أو لاحقة `.post1` أو `.dev0`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انقطاع الطلبات عند كل نشر جديد** | طفرة `HTTP 502` لمدة `30` ثانية ثم خروج برمز `137` (`SIGKILL`) | العملية لا تلتقط `SIGTERM` أو تشغّل تحت غلاف `sh -c` لا يمرر الإشارة | معالجة `SIGTERM` عبر إيقاف القبول وتصريف الطلبات الجارية وتشغيل العملية بصيغة `exec` |
| **2. تعارض المنفذ وقت الإقلاع** | `OSError: [Errno 98] Address already in use` | خدمة سابقة ما زالت تربط المنفذ أو عملية معلّقة لم تُغلق | فحص المنفذ بربط مقبس فعلي قبل التشغيل أو حجز منفذ مؤقت (`0`) في الاختبارات |
| **3. تمرير بناء فاشل بصمت في `CI`** | نجاح خط النشر رغم فشل سكربت الفحص الأولي | غياب `set -euo pipefail` أو وجود `\|\| true` بعد أمر حرج | فرض `set -euo pipefail` ومراجعة السكربتات عبر `audit_shell_script_safety()` |
| **4. تضخم الحاوية بحزم الاختبار و`CUDA`** | حجم صورة الإنتاج يتجاوز `3 GB` مع وجود `pytest` و`ruff` بداخلها | وضع أدوات التطوير في `[project].dependencies` وغياب فهرس `pytorch-cpu` | نقل أدوات التطوير إلى `[dependency-groups]` (`PEP 735`) وتثبيت فهرس `[[tool.uv.index]]` الصريح |
| **5. العبث أو انجراف ملفات القفل** | اختلاف سلوك النموذج بين بيئة الاختبار وخادم الإنتاج | تعديل ملفات الاعتماديات دون إعادة التحقق من بصمات `SHA-256` | تشغيل `verify_lock_manifest()` في بوابة البناء لرفض أي اختلاف في البصمة |
| **6. فشل تحليل إصدارات بايثون القياسية** | رفض نسخة صالحة مثل `1.20.1.post1` أو مقارنة خاطئة مع `1!2.0` | استخدام محلل `SemVer` نصي بدلاً من `PEP 440` | الاعتماد الكامل على `packaging.version.Version` و`SpecifierSet` |

---

## التطبيق العملي (`examples/`)

ينفّذ [`examples/linux_uv_ops.py`](examples/linux_uv_ops.py) كامل الفحوصات التشغيلية على نظامك مباشرةً: قياس مساحة القرص الحقيقية، وحجب الأسرار، وربط منفذ مؤقت، وتنفيذ أمر `subprocess`، وإرسال إشارة `SIGTERM` فعلية للعملية الحالية مع تصريف الطلبات، ثم تدقيق [`examples/sample_service/pyproject.toml`](examples/sample_service/pyproject.toml) ومطابقة بصمات `SHA-256` في [`examples/sample_service/uv_lock_manifest.json`](examples/sample_service/uv_lock_manifest.json) وحل قيود `PEP 440`.

```bash
# تشغيل معمل تشخيص لينكس وإشارة SIGTERM وتدقيق uv وPEP 440
PYTHONDONTWRITEBYTECODE=1 python3 examples/linux_uv_ops.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_linux_uv_checkpoint.py
```

### توزيع الوقت المقترح (120 دقيقة)

1. **مفاهيم إشارات `POSIX` وهندسة `uv` و`PEP 440` (25 دقيقة):** دراسة التوصية الافتراضية، وميزانية `T_drain`، والفرق بين `PEP 440` و`SemVer`.
2. **تشخيص لينكس وتصريف `SIGTERM` (35 دقيقة):** تشغيل `linux_uv_ops.py` وفحص `GracefulShutdownController` مع إشارة `SIGTERM` حقيقية.
3. **تدقيق `pyproject.toml` وبصمات `SHA-256` (30 دقيقة):** مراجعة `examples/sample_service/pyproject.toml` واختبار كشف التلاعب بملف القفل.
4. **واجب إثبات البناء (30 دقيقة):** إكمال مهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في [`tests/test_linux_uv_checkpoint.py`](tests/test_linux_uv_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [MIT — The Missing Semester: Shell Tools and Scripting](https://missing.csail.mit.edu/2020/shell-tools/) — شرح عملي لأدوات الطرفية، المتغيرات، ورموز الخروج وإدارة العمليات.
- [GNU Bash Reference Manual — The Set Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) — المرجع الرسمي لخيارات الحماية `-e` و`-u` و`pipefail` في سكربتات التشغيل.
- [uv — Modern Python Environment & Packaging Docs](https://docs.astral.sh/uv/) — التوثيق الرسمي لإدارة بيئات بايثون وقفل الاعتماديات وفهارس `PyTorch` المخصصة.
- [uv Guides — Working on Projects (`pyproject.toml` & `uv.lock`)](https://docs.astral.sh/uv/guides/projects/) — دليل عملي لبناء مشاريع بايثون حتمية باستخدام `hatchling` و`uv sync --frozen`.
- [PEP 440 — Version Identification and Dependency Specification](https://peps.python.org/pep-0440/) — المواصفة القياسية لترقيم الإصدارات والحقب (`Epochs`) وما قبل وبعد الإصدار في بايثون.
- [PEP 735 — Dependency Groups in `pyproject.toml`](https://peps.python.org/pep-0735/) — المعيار الرسمي لفصل مجموعات اعتماديات التطوير والاختبار (`[dependency-groups]`).

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Introduction to Linux (Full Course)](https://www.youtube.com/watch?v=sWbUDq4S6Y8) *(EN)* — أساسيات نظام لينكس وإدارة العمليات والصلاحيات من الطرفية.
- [Elzero Web School — Mastering Python — سلسلة تعلّم بايثون الكاملة](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي)* — أساسيات بايثون والبيئات المعزولة وإدارة الحزم.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — تحزيم الاعتماديات وتثبيت الإصدارات لضمان قابلية التكرار في الإنتاج.

[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقديم النماذج عبر REST و FastAPI](../03-rest-serving-and-fastapi/README.md)
