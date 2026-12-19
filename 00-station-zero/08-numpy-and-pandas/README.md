[الوحدة السابقة: واجهات البرمجة وتنسيق JSON](../07-apis-and-json/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: قواعد البيانات ولغة SQL](../09-sql-and-databases/README.md)

# التعامل مع البيانات باستخدام `NumPy` و`Pandas` (ووعي `PyArrow` و`Polars`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/08-numpy-and-pandas/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | حسب الحاجة (`As Needed` — أساسية لمسارات `02` و`03` و`06` و`07`) — دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` التوجيه المتجه ووعي `PyArrow`/`Polars` + `40 د` تشغيل خط تنظيف [`sample_orders.csv`](examples/sample_orders.csv) ومصفوفة التشابه + `35 د` تشخيص الأعطال وإكمال تحدي `# TODO` + `30 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) · [`examples/sample_orders.csv`](examples/sample_orders.csv) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_numpy_pandas_checkpoint.py`](tests/test_numpy_pandas_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في مشاريع الذكاء الاصطناعي والبيانات الحقيقية لا تصل البيانات في صورة جداول مثالية؛ بل تصل بصفوف مكررة، وأسماء مدن غير موحدة (`Riyadh` مقابل `riyadh`)، وكميات سالبة أو نصية شاذة (`-1` أو `"two"`)، وأسعار مخزنة كنصوص (`"450 SAR"`) أو مفقودة (`NaN`). عند معالجة هذه الجداول بحلقات `for` و`.iterrows()` ينهار الأداء بمقدار يتجاوز `50x–100x`، وعند تعديل شرائح الجداول دون وعي بنسخ الذاكرة تقع أخطاء `SettingWithCopy` الصامتة، وعند تعويض القيم المفقودة بمتوسط كامل الجدول قبل فصل بيانات الاختبار يتسرّب الاختبار إلى التدريب (`Data Leakage`).

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تنفيذ عمليات **التوجيه المتجه (`Vectorization`)** والتعميم (`Broadcasting`) في **`NumPy`** لحساب مصفوفة التشابه الجيبي (`Cosine Similarity`) بين المتجهات مع حماية صريحة ضد متجهات الطول الصفري.
- بناء خط تنظيف بيانات غير متطفّل (`Non-Mutating`) في [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) يقرأ ملف [`examples/sample_orders.csv`](examples/sample_orders.csv) الحقيقي، ويزيل التكرار والكميات والأسعار الفاسدة، ويعوّض القيم المفقودة بوسيط الفئة، ويحسب مؤشرات المدن والفئات متجهياً.
- مقارنة **`Pandas`** (مع أنواع **`PyArrow`** الحديثة) مقابل **`Polars`** و**`DuckDB`** لاتخاذ قرار معماري سليم حسب حجم البيانات.
- اجتياز جميع اختبارات [`tests/test_numpy_pandas_checkpoint.py`](tests/test_numpy_pandas_checkpoint.py) بنسبة `100%` (بما فيها اختبارات الصفوف الفاسدة والمكررة والسالبة والفارغة).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر محرك المعالجة الجدولية والعددية بناءً على حجم البيانات ونوع الحمل التشغيلي بدلاً من التمسك بأداة واحدة لكل حالة:

| المهمة أو حجم البيانات | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مصفوفات ومتجهات رقمية متجانسة** | **`NumPy`** (`float32`/`float64` + ضرب `@` وعمليات المحاور `axis`) | انتقل إلى **`PyTorch`** أو **`JAX`** عند الحاجة للتسريع على GPU أو الاشتقاق الآلي | حلقات `for` المتداخلة على عناصر المصفوفة في بايثون الخالص |
| **استكشاف وتنظيف جداول حتى `~500 MB`** | **`Pandas 2.x/3.x`** مع تفعيل أنواع **`PyArrow`** (`dtype_backend="pyarrow"` أو `string[pyarrow]`) | استخدم **`Polars`** إذا تكرر تشغيل خط التنظيف يومياً أو تجاوزت البيانات سعة الذاكرة | الاعتماد على أعمدة `object` النصية البطيئة أو استخدام `.iterrows()` |
| **خطوط ETL سريعة وملفات `1–50 GB`** | **`Polars`** (`LazyFrame` + تنفيذ متعدد الأنوية + `Parquet`) | استخدم **`DuckDB`** إذا كان الفريق يفضّل SQL مباشر على ملفات `Parquet`/`CSV` | تحميل ملف CSV بحجم `8 GB` دفعة واحدة عبر `pd.read_csv()` العادي |
| **تحليلات SQL محلية فوق DataFrames** | **`DuckDB`** (قراءة مباشرة بدون نسخ فوق `PyArrow` و`Pandas` و`Polars`) | استخدم **`PostgreSQL`** عند الحاجة لكتابة متزامنة متعددة المستخدمين (`OLTP`) | نسخ الجدول بين عدة ملفات CSV وسيطة فقط لتنفيذ تجميع `GROUP BY` |

> **متى لا تستخدم `Pandas` (قرار `PyArrow` و`Polars` و`DuckDB` في 2026)؟**
> تظل **`Pandas`** خياراً عملياً للتحليل الاستكشافي السريع والتكامل المباشر مع `scikit-learn` عندما يكون حجم البيانات بضع مئات من الميغابايت، خاصةً مع تفعيل أنواع **`PyArrow`** التي تخفّض استهلاك الذاكرة للأعمدة النصية وتتعامل مع القيم المفقودة بوضوح دون تحويل الأعداد الصحيحة صمتاً إلى `float64`. أما إذا تجاوز حجم بياناتك `1–2 GB`، أو احتجت تنفيذاً متوازياً متعدد الأنوية وتقييماً كسولاً (`Lazy Evaluation`) يختصر القراءة من ملفات `Parquet`، فانتقل مباشرةً إلى **`Polars`** أو **`DuckDB`** بدلاً من إهدار ساعات في ترقيع ذاكرة `Pandas`.

---

## تدفق تنظيف البيانات ومعادلة التشابه الجيبي

```mermaid
flowchart LR
    CSV["sample_orders.csv (13 صفاً)"] --> DEDUP["drop_duplicates()"]
    DEDUP --> NORM["توحيد النصوص وفحص qty > 0"]
    NORM --> PRICE["parse_sar_prices() + رفض <= 0"]
    PRICE --> IMPUTE["تعويض NaN بوسيط الفئة"]
    IMPUTE --> KPI["حساب revenue_sar متجهياً + groupby()"]
```

لحساب التشابه بين أي متجهي تضمين $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ دفعةً واحدة لمصفوفة $\mathbf{X} \in \mathbb{R}^{n \times d}$ دون حلقات، نطبّع كل صف بقسمته على طوله الإقليدي $\|\mathbf{x}_i\|_2 = \sqrt{\sum_{j=1}^{d} x_{ij}^2}$ ثم نضرب المصفوفة في منقولها:

$$\hat{\mathbf{X}}_i = \frac{\mathbf{x}_i}{\|\mathbf{x}_i\|_2}, \qquad \mathbf{S} = \hat{\mathbf{X}}\hat{\mathbf{X}}^\top, \qquad S_{ij} = \cos(\theta_{ij}) = \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\|_2 \|\mathbf{x}_j\|_2}$$

*(ملاحظة تمهيدية: تمنحك هذه المعادلة الحدس التشغيلي للتطبيع وضرب المصفوفات `@` الآن، وتُبنى قواعدها الجبرية بالتفصيل لاحقاً في وحدات الرياضيات التأسيسية.)*

---

## أعطال `NumPy` و`Pandas` الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. استخدام `.iterrows()` في التنظيف** | استغراق دالة بسيطة `40 ثانية` بدلاً من `40 مللي ثانية` | إنشاء كائن `Series` لكل صف داخل حلقة بايثون | استبدل الحلقة بعمليات `NumPy`/`Pandas` المتجهة (`*` و`np.where` و`.str`) |
| **2. فخ الفهرسة المتسلسلة (`SettingWithCopy`)** | تعديل العمود لا ينعكس على الجدول الأصلي أو يعدّله صمتاً بشكل غير متوقع | الكتابة على شريحة فرعية عبر `df[mask]["col"] = val` | اعمل على `.copy()` صريح عند بداية الدالة واستخدم `.loc[mask, "col"] = val` دائماً |
| **3. تسرّب البيانات عند التعويض (`Data Leakage`)** | دقة مبالغ فيها أثناء التقييم تنهار في الإنتاج | حساب الوسيط أو المتوسط على كامل الجدول قبل تقسيم `Train / Test` | احسب إحصاءات التعويض من مجموعة التدريب فقط ثم طبّقها على الاختبار |
| **4. ابتلاع القيم الفاسدة بصمت (`errors="coerce"`)** | تحوّل أسعار نصية فاسدة إلى `NaN` أو قبول سعر سالب `-90 SAR` دون إنذار | عدم قياس نسبة القيم المتحولة إلى `NaN` وعدم رفض الأسعار `<= 0` | سجّل `missing_prices_imputed` في تقرير جودة البيانات وارفض `price <= 0` قبل التعويض |
| **5. القسمة على طول صفري في التشابه الجيبي** | ظهور `NaN` في صف وعمود كاملين من مصفوفة التشابه وإفساد الترتيب | وجود متجه صفري `[0.0, 0.0, 0.0]` لم يُفحص قبل القسمة على `norms` | افحص `np.any(norms == 0.0)` وارفع `ValueError` صريحاً قبل التطبيع |
| **6. تضخم الذاكرة بأعمدة `object` النصية** | استهلاك `4x–8x` من حجم الملف الأصلي على القرص داخل الذاكرة | تخزين كل نص ككائن Python منفصل في `Pandas` التقليدي | استخدم `string[pyarrow]` أو `category` للأعمدة منخفضة التنوع أو انتقل إلى `Polars` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لتشغيل تجربة مقارنة الأداء ومصفوفة التشابه في `NumPy`، وتحميل ملف [`examples/sample_orders.csv`](examples/sample_orders.csv) الفعلي وتنظيفه، ثم إكمال تحدي المتعلّم غير المحلول (`# TODO`) لحساب مؤشرات الفئات وعلم الطلبات عالية القيمة متجهياً.
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/clean_orders_pipeline.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_numpy_pandas_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **مفاهيم التوجيه المتجه ومقارنة `Pandas`/`PyArrow`/`Polars`/`DuckDB` (30 دقيقة):** استيعاب `shape` و`axis` و`Broadcasting` ومعيار اختيار المحرك الجدولي المناسب.
2. **التطبيق التفاعلي على `sample_orders.csv` (40 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) وفحص التكرار وتوحيد المدن وتحويل أسعار `SAR` والتعويض بوسيط الفئة.
3. **تشخيص الأعطال وإكمال تحدي `# TODO` (35 دقيقة):** كسر دالة التشابه بمتجه صفري، وفحص فخ الفهرسة المتسلسلة، وبناء تقرير الفئات والطلبات عالية القيمة (`high_value`) متجهياً في خلية `# TODO`.
4. **بوابة إثبات البناء (30 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_numpy_pandas_checkpoint.py`](tests/test_numpy_pandas_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [NumPy — Absolute Basics for Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) — الدليل الرسمي المفتوح للعمل مع المصفوفات والحوسبة المتجهة في `NumPy`.
- [NumPy Official Quickstart](https://numpy.org/doc/stable/user/quickstart.html) — المرجع السريع للمحاور (`axis`) والتعميم (`Broadcasting`) والضرب المصفوفي (`@`).
- [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) — المرجع الرسمي المختصر لتنظيف الجداول والتجميع وإعادة التشكيل.
- [Pandas — Indexing & Selecting Data (`loc` vs `iloc`)](https://pandas.pydata.org/docs/user_guide/indexing.html) — قواعد الفهرسة السليمة وتفادي أخطاء النسخ المتسلسل (`SettingWithCopy`).
- [Pandas — PyArrow Functionality](https://pandas.pydata.org/docs/user_guide/pyarrow.html) — تفعيل أنواع `PyArrow` الحديثة لتحسين الذاكرة وأداء القراءة في `Pandas`.
- [Polars User Guide](https://docs.pola.rs/) — الدليل الرسمي لمحرك الجداول عالي الأداء (`LazyFrame` متعدد الأنوية) عند تجاوز حدود `Pandas`.
- [DuckDB Documentation](https://duckdb.org/docs/stable/) — تشغيل تحليلات SQL محلية فائقة السرعة مباشرة فوق `Pandas` و`PyArrow` و`Parquet`.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN — دورة عملية في معالجة الجداول والمصفوفات عبر NumPy وPandas)*.
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN — تطبيقات تنظيف البيانات وتحليلها باستخدام Python)*.
- [3Blue1Brown — Essence of Linear Algebra (قائمة تشغيل، 16 محاضرة)](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) *(EN — حدس المتجهات والمصفوفات والتحويلات الخطية للذكاء الاصطناعي)*.

[الوحدة السابقة: واجهات البرمجة وتنسيق JSON](../07-apis-and-json/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: قواعد البيانات ولغة SQL](../09-sql-and-databases/README.md)
