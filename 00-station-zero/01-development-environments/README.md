[الرئيسية](../../README.md) · [محطة صفر](../README.md) · [الوحدة التالية: أساسيات لغة بايثون](../02-python/README.md)

# بيئات التطوير المعزولة وإدارة الاعتماديات (`uv` و`.env`)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — معمل عملي (`Hands-on Lab`) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` مفاهيم ومفاضلات + `30 د` إعداد بيئة `uv` وفحص `.env` + `20 د` كسر وتشخيص + `20 د` بوابة `pytest`) |
| **المتطلب السابق** | طرفية Linux أو macOS أو Windows (`WSL2`)، أو بيئة `Google Colab` |
| **ملفات العمل** | [`examples/setup_project.sh`](examples/setup_project.sh) · [`examples/check_env.py`](examples/check_env.py) · [`examples/sample.env.example`](examples/sample.env.example) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_env_checkpoint.py`](tests/test_env_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

أكبر سبب لتعطل مشاريع الذكاء الاصطناعي عند نقلها من جهاز إلى آخر ليس خلل الخوارزمية، بل **انجراف الاعتماديات (`Dependency Drift`)** و**تلوث بيئة بايثون النظامية (`Global Python`)**. تثبيت حزم مثل `numpy` و`pydantic` و`torch` مباشرة على مستوى النظام يكسر المشاريع القديمة بصمت، بينما الاعتماد على ملف `requirements.txt` غير مقفول (`unpinned`) ينتج إصدارات مختلفة بين جهازك وخادم الإنتاج خلال أسابيع.

إلى جانب عزل الحزم، تتسبب ملفات المتغيرات البيئية `.env` في نوعين متكررين من الحوادث: أخطاء تشغيلية صامتة بسبب مفاتيح ناقصة أو قيم غير مقتبسة تحتوي مسافات، وحوادث أمنية حرجة عند تسرب مفاتيح حية (`sk-...` أو `ghp_...` أو `hf_...`) داخل ملف قالب متتبّع في Git.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تهيئة بيئة مشروع معزولة وحتمية باستخدام `uv` مع ملفات `pyproject.toml` و`uv.lock` عبر [`examples/setup_project.sh`](examples/setup_project.sh).
- تشغيل أداة التشخيص [`examples/check_env.py`](examples/check_env.py) للتحقق من إصدار بايثون، وعزل البيئة (`sys.prefix != sys.base_prefix`)، وتوافر أدوات الطرفية (`uv` و`git`).
- فرض فحص برمجي صارم لملفات `.env` عبر الدالة `validate_env_file()` لكشف المفاتيح الناقصة، والأسطر المشوهة، والقيم النائبة غير المستبدلة (`YOUR_API_KEY`)، وتسريب المفاتيح الحية.
- اجتياز جميع اختبارات [`tests/test_env_checkpoint.py`](tests/test_env_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

ابدأ كل مشروع بايثون وذكاء اصطناعي جديد بأداة **`uv` مع `pyproject.toml` و`uv.lock`** كخيار افتراضي، وانتقل إلى البدائل فقط عند تحقق شروطها المحددة:

| الأداة | التوصية الافتراضية ومتى تختارها | نقطة القوة الحاسمة | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **`uv` + `pyproject.toml` + `uv.lock`** | **الافتراضي الموصى به (2026)** لجميع مشاريع بايثون وAI والخدمات الإنتاجية وCI | تثبيت أسرع بمقدار 10 إلى 100 مرة من `pip`، وتثبيت نسخ بايثون نفسها، وقفل حتمي عبر الأنظمة (`uv.lock`) | الاكتفاء بأمر `uv pip install` دون ملف `pyproject.toml` و`uv.lock` |
| **`python3 -m venv` + `pip`** | **بديل احتياطي** عندما تكون على خادم مقيّد بلا صلاحية تثبيت `uv` | مدمجة داخل المكتبة القياسية لبايثون دون أدوات خارجية | تشغيل `pip freeze > requirements.txt` من بيئة نظام غير نظيفة |
| **`conda` / `mamba` / `pixi`** | عند الحاجة لإدارة مكتبات نظام ثنائية غير بايثونية (`CUDA` أو `GDAL` أو `FFmpeg`) محلياً | تعزل حزم C/C++ وبايثون معاً في شجرة واحدة | خلط `conda install` مع `pip install` عشوائياً داخل نفس البيئة دون خطة قفل |
| **`Docker` / `DevContainer`** | عند نشر خدمة إنتاجية أو توحيد بيئة فريق يعمل على Linux وmacOS وWindows | تعزل نظام التشغيل بالكامل ومكتبات النظام والحزم | بناء حاويات دون قفل `uv.lock` مما يغير الصورة في كل بناء |
| **`Google Colab`** | للتجارب التفاعلية السريعة أو عند الحاجة المؤقتة إلى معالج رسومي (`T4 GPU`) | بيئة سحابية فورية دون إعداد محلي مع `Colab Secrets` | الاعتماد عليها لتطوير حزم ومستودعات إنتاجية طويلة العمر |

> **متى لا تستخدم `uv` أو البيئة المحلية أصلاً؟**
> لا تضيع وقتاً في ضبط بيئة محلية معقدة على حاسوبك إذا كنت تريد فقط تشغيل تجربة استكشافية لمرة واحدة تحتاج بطاقة رسومية (`GPU`) غير متوفرة محلياً (استخدم `Google Colab` مباشرة مع `Colab Secrets`). وكذلك، إذا كان المشروع يعتمد على مكتبات نظام غير متوفرة كحزم بايثون قياسية (مثل مكتبات جغرافية أو تعريفات `CUDA` مخصصة على عدة أنظمة تشغيل)، فانقل البيئة إلى **`Docker`** أو **`pixi`** بدلاً من إجبار كل مطور على تثبيت حزم النظام يدوياً.

---

## دورة إعداد المشروع والطرفية الأساسية

```mermaid
flowchart LR
    INIT["1. uv init + pyproject.toml"] --> VENV["2. uv venv .venv"]
    VENV --> LOCK["3. uv lock + uv sync --frozen"]
    LOCK --> ENV["4. Copy sample.env.example to .env"]
    ENV --> CHECK["5. uv run python examples/check_env.py"]
    CHECK --> TEST["6. uv run pytest tests/"]
```

### أوامر الطرفية اليومية (`Linux / macOS / WSL2`)

| الأمر | الوظيفة العملية | مثال مباشر |
| :--- | :--- | :--- |
| `pwd` | طباعة المسار الكامل للمجلد الحالي | `pwd` |
| `ls -la` | عرض جميع الملفات بما فيها المخفية (`.env` و`.venv` و`.git`) | `ls -la` |
| `mkdir -p` | إنشاء مجلد والمجلدات الأب له بأمان دون خطأ إذا وُجد مسبقاً | `mkdir -p /tmp/sdc-env-lab` |
| `command -v python3` | التحقق من المسار الفعلي لمفسر بايثون الذي ستنفذه الطرفية | `command -v python3` |
| `bash -n <script>` | فحص صحة قواعد سكربت Bash دون تنفيذه | `bash -n examples/setup_project.sh` |
| `env \| grep -i app` | فحص متغيرات البيئة المحملة حالياً دون طباعة كل الأسرار | `env \| grep -i app` |

---

## أعطال البيئات الشائعة ودليل التشخيص السريع

| العطل الإنتاجي أو المحلي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختفاء حزمة رغم تثبيتها** | `ModuleNotFoundError` بعد تشغيل `pip install` أو `uv pip install` | تثبيت الحزمة في مفسر وتشغيل الكود بمفسر آخر (بايثون النظام مقابل `.venv`) | شغّل `examples/check_env.py` وتحقق من أن `Isolated Env : YES` أو نفّذ عبر `uv run` |
| **2. كسر التثبيت على خادم زميلك أو CI** | تعارض نسخ `pydantic` أو `numpy` رغم استخدام نفس `requirements.txt` | غياب ملف قفل حتمي (`uv.lock`) يثبّت الشجرة الفرعية لكل الحزم | اعتمد `pyproject.toml` مع `uv.lock` واستخدم `uv sync --frozen` داخل CI |
| **3. قيم `.env` مقطوعة أو خاطئة وقت التشغيل** | متغير بيئي يحمل كلمة واحدة فقط أو يفشل التحميل بسطر مشوه | كتابة مسافات غير مقتبسة مثل `APP_NAME=My App` أو علامة اقتباس غير مغلقة | ضع علامات اقتباس مزدوجة حول القيم المحتوية على مسافات وتحقق عبر `validate_env_file()` |
| **4. تشغيل الخدمة بقيم نائبة (`Placeholders`)** | خطأ مصادقة `401 Unauthorized` غامض بعد النشر | نسيان استبدال `OPENAI_API_KEY=YOUR_API_KEY` المنسوخ من القالب | أوقف الإقلاع مبكراً عند اكتشاف أي قيمة نائبة في `placeholder_keys` |
| **5. تسريب مفتاح API حي داخل Git** | تنبيه `GitHub Push Protection` أو ظهور `sk-...` في ملف قالب `.env.example` | لصق مفتاح حقيقي داخل ملف متتبّع أو نسيان إدراج `.env` في `.gitignore` | أبقِ `.env` داخل `.gitignore` دائماً، وشغّل فحص `check_env.py` ضد ملفات القوالب قبل الرفع، وألغِ أي مفتاح تسرّب فوراً |
| **6. فشل `python3 -m venv` على Linux** | رسالة `ensurepip is not available` على Ubuntu/Linux Mint | غياب حزمة `python3-venv` على مستوى نظام التشغيل | استخدم `uv venv` (يدير بايثون ذاتياً دون الحاجة لحزمة النظام) أو ثبّت `python3-venv` |

---

## التطبيق العملي (`examples/`)

تحتوي هذه الوحدة على ثلاثة ملفات جاهزة للتشغيل والفحص المباشر:
- [`examples/setup_project.sh`](examples/setup_project.sh): سكربت تهيئة مشروع متكامل محمي بآلية `set -euo pipefail` يعتمد `uv` و`pyproject.toml` و`uv.lock` افتراضياً مع مسار احتياطي موثّق عبر `venv + pip`.
- [`examples/check_env.py`](examples/check_env.py): أداة تشخيص قابلة للاستيراد والتشغيل من الطرفية، تفحص إصدار بايثون وعزل البيئة وأدوات `uv`/`git`، وتنفّذ فحص `.env` الكامل عبر `validate_env_file()`.
- [`examples/sample.env.example`](examples/sample.env.example): قالب آمن خالٍ من الأسرار يُرفع إلى Git ليكون العقد المرجعي لمفاتيح البيئة المطلوبة.

شغّل أوامر التحقق الأساسية من داخل مجلد الوحدة:

```bash
bash -n examples/setup_project.sh
PYTHONDONTWRITEBYTECODE=1 python3 examples/check_env.py
PYTHONDONTWRITEBYTECODE=1 python3 examples/check_env.py --json
```

### توزيع الوقت المقترح (90 دقيقة)

1. **القراءة والمفاضلات (20 دقيقة):** استيعاب الفرق بين `uv` و`venv` و`conda` و`Docker`، وقواعد عزل `.env`.
2. **التهيئة العملية (30 دقيقة):** تشغيل [`examples/setup_project.sh`](examples/setup_project.sh) داخل مجلد معزول في `/tmp` ومقارنة سلوك `check_env.py` داخل البيئة وخارجها.
3. **الكسر والتشخيص (20 دقيقة):** إنشاء ملف `.env` يحتوي على مفتاح ناقص، وسطر غير مقتبس، وقيمة `YOUR_API_KEY`، ومفتاح تجريبي بصيغة `sk-...` ومراقبة رصد `check_env.py` لكل حالة.
4. **بوابة إثبات البناء (20 دقيقة):** إكمال [`assignment.md`](assignment.md) واجتياز [`tests/test_env_checkpoint.py`](tests/test_env_checkpoint.py) عبر `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [uv — Modern Python Environment & Package Manager](https://docs.astral.sh/uv/) — التوثيق الرسمي لأداة `uv` لإدارة نسخ بايثون والبيئات الافتراضية بسرعة وحتمية.
- [uv Guides — Working on Projects (`pyproject.toml` & `uv.lock`)](https://docs.astral.sh/uv/guides/projects/) — الدليل العملي الرسمي لإنشاء المشاريع وتثبيت الحزم وقفل الاعتماديات عبر `uv.lock`.
- [Python Official Tutorial — Virtual Environments and Packages](https://docs.python.org/3/tutorial/venv.html) — المرجع القياسي لفهم آلية عمل البيئات الافتراضية في بايثون.
- [Python `venv` Library Reference](https://docs.python.org/3/library/venv.html) — تفاصيل تفعيل البيئات الافتراضية على Linux وmacOS وWindows.
- [MIT — The Missing Semester (Shell Tools & Scripting)](https://missing.csail.mit.edu/2020/shell-tools/) — شرح تطبيقي لأساسيات الطرفية وكتابة سكربتات Shell الآمنة.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Introduction to Linux (Full Course)](https://www.youtube.com/watch?v=sWbUDq4S6Y8) *(EN — مرجع كامل؛ ركّز على فصول الطرفية والملفات ومتغيرات البيئة)*.
- [Elzero Web School — Mastering Python (سلسلة كاملة)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي — راجع دروس تهيئة المحرر وتثبيت بيئة بايثون)*.

[الرئيسية](../../README.md) · [محطة صفر](../README.md) · [الوحدة التالية: أساسيات لغة بايثون](../02-python/README.md)
