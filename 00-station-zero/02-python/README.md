[الوحدة السابقة: بيئات التطوير](../01-development-environments/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: Git وGitHub](../03-git-and-github/README.md)

# أساسيات بايثون الهندسية وهيكلة الحزم (`Typing` و`dataclasses` و`pyproject.toml` و`pytest`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/02-python/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` مفاهيم التصميم والأنواع والحزم + `50 د` تطبيق الدفتر التفاعلي + `35 د` كسر وتشخيص + `35 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 01 — بيئات التطوير المعزولة](../01-development-environments/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/typed_pipeline.py`](examples/typed_pipeline.py) · [`examples/sample_pyproject.toml`](examples/sample_pyproject.toml) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_python_checkpoint.py`](tests/test_python_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كتابة كود بايثون يعمل لمرة واحدة داخل خلية Notebook يختلف جذرياً عن بناء وحدات هندسية قابلة للاختبار وإعادة الاستخدام في أنظمة الذكاء الاصطناعي. أغلب أعطال خطوط البيانات وتطبيقات النماذج اللغوية تعود لأربعة أسباب متكررة: تمرير قواميس خام بلا أنواع (`dict[str, Any]`)، وإخفاء الأخطاء عبر `except Exception: pass`، وتعديل القوائم الافتراضية أو قوائم المستدعي بصمت، وحشر المنطق داخل ملف واحد بلا هيكلة حزمة (`pyproject.toml`) ولا اختبارات وحدة (`pytest`).

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- نمذجة البيانات الداخلية بسجلات غير قابلة للتعديل (`@dataclass(frozen=True, slots=True)`) مع فحوصات صارمة داخل `__post_init__` تمنع حتى فخ قبول `bool` كرقم `int`.
- معالجة تدفقات البيانات بكفاءة ذاكرة ثابتة $O(1)$ عبر `Iterator` و`yield`، مع فصل واضح بين السجلات الصالحة والسجلات المرفوضة (`IngestionReport` / `Quarantine`).
- كتابة دوال نقية خالية من خطأ المعاملات الافتراضية القابلة للتعديل (`items=[]`) وقابلة للاختبار المباشر عبر `pytest`.
- هيكلة مشروع بايثون قياسي عبر ملف [`examples/sample_pyproject.toml`](examples/sample_pyproject.toml) وفحصه آلياً باستخدام المكتبة القياسية `tomllib`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر مستوى الصرامة وهيكلة البيانات بناءً على موقع الكود داخل النظام، لا بالعادة العشوائية:

| الطبقة أو المهمة | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **نماذج البيانات الداخلية** | **`@dataclass(frozen=True, slots=True)`** مع Type Hints حديثة (`Python 3.11+`) | استخدم `Pydantic v2` فوراً عند حدود البيانات غير الموثوقة (مدخلات HTTP وJSON ومخرجات LLM) | تمرير قواميس خام (`row["k"]`) عبر 5 دوال دون توثيق شكلها |
| **معالجة المجموعات الكبيرة** | **Generators (`yield`)** و`Iterator` لتدفق السجلات سطراً بسطر | استخدم `list` عند الحاجة للوصول العشوائي (`indexing`) أو المرور المتكرر أو `len()` | تحميل ملايين الأسطر في قائمة واحدة بالذاكرة لمجرد حساب مجموع أو ترشيح |
| **تنظيم الحزم والاعتماديات** | **مخطط `src/` + `pyproject.toml`** (معيار PEP 621) مع `uv` و`ruff` | ملف سكربت واحد مستقل يكفي للأدوات الصغيرة المؤقتة (أقل من `150` سطراً بلا اختبارات متعددة) | استخدام حيل `sys.path.append("../../..")` أو الاعتماد على `setup.py` القديم |
| **معالجة الأخطاء** | **استثناءات نطاق صريحة (`PipelineValidationError`)** أو عزل الصفوف المعيبة (`Quarantine`) | استخدم `strict=True` في اختبارات CI، وعزل السجلات (`Quarantine`) في خطوط استيعاب البيانات الضخمة | كتابة `except Exception: pass` التي تبتلع الأعطال وتخرج بيانات فاسدة بصمت |
| **التحقق والاختبار** | **`pytest`** مع دوال نقية (`Pure Functions`) لا تعتمد على حالة عالمية | استخدم اختبارات تكامل إضافية عند ربط قواعد بيانات أو واجهات شبكة خارجية | الاكتفاء بطباعة `print()` يدوية داخل الدفتر كبديل عن اختبارات قابلة للتكرار |

> **متى لا تبني حزمة `src/` كاملة ولا تستخدم `@dataclass`؟**
> لا تبالغ في الهندسة (`Over-engineering`) عند كتابة سكربت استكشافي سريع لمرة واحدة (مثل فحص سريع لملف CSV من `40` سطراً في جلسة استكشاف أولية). في المقابل، بمجرد أن يتجاوز الكود سكربتاً مؤقتاً، أو يُستورد من أكثر من ملف، أو يدخل في مسار تقييم وإنتاج الذكاء الاصطناعي، فإن تحويله إلى دوال نقية مكتوبة الأنواع مع `pyproject.toml` واختبارات `pytest` يوفر ساعات من تتبع الأخطاء الصامتة.

---

## المعمارية وتدفق خط المعالجة النظيف

```mermaid
flowchart LR
    RAW["Raw Dict Stream (Iterable)"] --> GEN["Lazy Parser (yield + Type Checks)"]
    GEN -- "Valid" --> DC["Frozen TicketRecord (@dataclass)"]
    GEN -- "Invalid" --> QUAR["Quarantine List (RejectedRow)"]
    DC --> PURE["Pure Functions (filter / summarize)"]
    PURE --> TEST["pytest Automated Checkpoint"]
    TOML["pyproject.toml (PEP 621)"] --> PKG["tomllib Manifest Validator"]
```

---

## أعطال بايثون الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فخ المعامل الافتراضي القابل للتعديل** | قائمة تتضخم بين استدعاءات مستقلة للدالة `def f(x, tags=[])` | بايثون يُقيّم القيمة الافتراضية مرة واحدة فقط وقت تعريف الدالة | استخدم `tags: Iterable[str] \| None = None` وأنشئ قائمة جديدة داخل الدالة |
| **2. تعديل قائمة المستدعي بالخطأ** | تغيّر القائمة الأصلية خارج الدالة بعد تمريرها للمعالجة | تنفيذ `.append()` أو `.sort()` مباشرة على المرجع المُمرَّر | انسخ المدخلات (`list(record_tags)`) أو اعتمد `tuple` وهياكل `frozen=True` |
| **3. فخ `bool` داخل `isinstance(..., int)`** | تمرير `priority=True` يُقبل صمتاً كأنه `1` في بايثون | النوع `bool` يرث من `int` في بايثون (`isinstance(True, int) is True`) | افحص `isinstance(val, bool)` صراحةً وارفضه قبل فحص `isinstance(val, int)` |
| **4. ابتلاع الأخطاء عبر `except Exception: pass`** | انخفاض دقة النموذج أو اختفاء نصف السجلات دون أي رسالة خطأ | التقاط كل الاستثناءات وتجاهلها يخفي أخطاء البيانات والأنواع معاً | التقط استثناءً محدداً وسجّله داخل قائمة عزل (`RejectedRow`) أو أعد إطلاقه بوضع `strict=True` |
| **5. استهلاك الذاكرة المفاجئ (`OOM`)** | توقف العملية عند معالجة ملف JSONL بحجم `4 GB` | بناء قائمة كاملة `[parse(x) for x in f]` بدلاً من التدفق الكسول | استخدم مولدات `yield` (`Iterator`) لمعالجة سجل واحد في كل خطوة بذاكرة $O(1)$ |
| **6. فشل الاستيراد عند تشغيل `pytest`** | `ModuleNotFoundError` محلياً أو تضارب وحدات لها نفس الاسم في CI | غياب `pyproject.toml` والاعتماد على تشغيل الكود من مجلد واحد فقط | عرّف الحزمة داخل `pyproject.toml` وفعّل `addopts = "--import-mode=importlib"` في `pytest` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لتنفيذ تجارب فخ المعامل الافتراضي، ومقارنة استهلاك الذاكرة (`sys.getsizeof`) بين القوائم والمولدات، وفحص `pyproject.toml` عبر `tomllib`، ثم حل خلية التحدي غير المحلولة (`# TODO`).
2. شغّل المثال الهندسي المستقل [`examples/typed_pipeline.py`](examples/typed_pipeline.py) وافحص نموذج الحزمة [`examples/sample_pyproject.toml`](examples/sample_pyproject.toml):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/typed_pipeline.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_python_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **المفاهيم والأنواع وهيكلة الحزم (30 دقيقة):** مراجعة Type Hints (`Python 3.11+`)، و`@dataclass(frozen=True, slots=True)`، ومخطط `pyproject.toml` (PEP 621).
2. **التطبيق التفاعلي في الدفتر (50 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) ومراقبة سلوك المولدات وعزل السجلات المعيبة وفحص `tomllib`.
3. **الكسر والتشخيص وإكمال التحدي (35 دقيقة):** اختبار حالات الفشل (مثل `priority=True`، وتصنيف غير مدعوم، وملف TOML ناقص) وحل دالة `# TODO` داخل الدفتر.
4. **بوابة إثبات البناء (35 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_python_checkpoint.py`](tests/test_python_checkpoint.py) بالكامل.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Python Official Tutorial](https://docs.python.org/3/tutorial/) — المرجع الرسمي الشامل للدوال وهياكل البيانات والوحدات والتعامل مع الأخطاء.
- [Python Typing Official Docs](https://docs.python.org/3/library/typing.html) — الدليل الرسمي لتوثيق الأنواع والتحقق الساكن في بايثون الحديثة.
- [Python `dataclasses` Documentation](https://docs.python.org/3/library/dataclasses.html) — تصميم هياكل بيانات واضحة مع `frozen=True` و`slots=True`.
- [Python Packaging User Guide — Writing `pyproject.toml`](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) — الدليل القياسي لهيكلة حزم بايثون وفق معيار PEP 621.
- [pytest Official Documentation — Getting Started](https://docs.pytest.org/en/stable/getting-started.html) — كتابة وتشغيل اختبارات الوحدة والانحدار في بايثون.
- [PEP 8 — Style Guide for Python Code](https://peps.python.org/pep-0008/) — قواعد الصياغة والتسمية القياسية في مشاريع بايثون الاحترافية.

### شروحات فيديو مختارة (YouTube)
- [Elzero Web School — Mastering Python (سلسلة كاملة)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي — راجع دروس الدوال وهياكل البيانات والوحدات)*.
- [Codezilla — مقدمة شاملة في البرمجة ولغة بايثون](https://www.youtube.com/watch?v=XhQsG1YRvOg) *(عربي — مدخل تطبيقي لمن يحتاج مراجعة الأساسيات البرمجية)*.
- [Programming with Mosh — Python Full Course for Beginners](https://www.youtube.com/watch?v=_uQrJ0TkZlc) *(EN — مرجع إضافي اختياري لمراجعة الأساسيات خارج وقت الوحدة)*.

[الوحدة السابقة: بيئات التطوير](../01-development-environments/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: Git وGitHub](../03-git-and-github/README.md)
