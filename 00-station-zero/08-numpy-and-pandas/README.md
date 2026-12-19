[⬅️ الوحدة السابقة](../07-apis-and-json/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../09-sql-and-databases/README.md)

---

# الوحدة 08 — `NumPy & Pandas` | التعامل مع المصفوفات والبيانات الجدولية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/08-numpy-and-pandas/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | حسب الحاجة (`As Needed` — أساسية لمسارات `02`، `03`، `06`، `07`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) · [`examples/sample_orders.csv`](examples/sample_orders.csv) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في المشاريع الواقعية، نادراً ما تكون البيانات نظيفة؛ إذ تظهر فيها صفوف مكررة، وقيم مفقودة (`NaN`)، وأرقام مخزنة كنصوص مثل `"150 SAR"`، وتنسيقات غير موحدة.  
توفر مكتبة **NumPy** العمليات المتجهة السريعة (`Vectorization`) التي تُبنى عليها مصفوفات التعلّم العميق وحسابات التشابه (`Cosine Similarity`)، بينما توفر **Pandas** أدوات تنظيف وتجميع الجداول (`DataFrames`) لتحويل البيانات الفوضوية إلى مدخلات نظيفة جاهزة للتحليل والنماذج.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. تطبيق العمليات المتجهة (`Vectorization` و`Broadcasting`) في `NumPy` بدلاً من حلقات `for` البطيئة.
2. فحص أشكال المصفوفات (`shape`، `dtype`، `axis`) وحساب التشابه الجيبي (`Cosine Similarity`) بين المتجهات.
3. تنظيف جدول بيانات واقعي في `Pandas` (إزالة التكرار، تحويل الأنواع، معالجة القيم المفقودة والشاذة).
4. تلخيص البيانات باستخدام `groupby()` و`agg()` وتجنّب تحذير النسخ الشهير (`SettingWithCopyWarning`).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) خط تنظيف البيانات القياسي في Pandas

```mermaid
flowchart LR
    LOAD["read_csv()"] --> INSPECT["info() & isna().sum()"]
    INSPECT --> DEDUP["drop_duplicates()"]
    DEDUP --> TYPES["تحويل النصوص إلى أرقام وتواريخ"]
    TYPES --> CLEAN["معالجة الشواذ والقيم المفقودة"]
    CLEAN --> AGG["groupby() & KPIs"]
```

### ب) متى تستخدم NumPy مقابل Pandas؟

| المكتبة | وحدة البناء الأساسية | الأنسب لـ | مثال في الذكاء الاصطناعي |
| :--- | :--- | :--- | :--- |
| **`NumPy`** | `ndarray` (مصفوفات متجانسة سريعة جداً) | الجبر الخطي، المتجهات، والصور | حساب تشابه `Embeddings` أو تطبيع الميزات |
| **`Pandas`** | `DataFrame` (جداول بأعمدة متعددة الأنواع) | استكشاف البيانات، التنظيف، وعمليات الدمج (Joins) | تحضير بيانات العملاء قبل تدريب `XGBoost` |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الخفي | الحل الصحيح |
| :--- | :--- | :--- |
| استخدام `for row in df.iterrows()` على آلاف الصفوف | بطء شديد يصل إلى 100× مقارنة بالعمليات المتجهة | استبدله بعمليات `NumPy`/`Pandas` المتجهة |
| تعديل شريحة من الجدول مباشرة: `df[df.x > 0]["y"] = 1` | يطلق `SettingWithCopyWarning` وقد لا يُحفظ التعديل! | استخدم `.copy()` أو `.loc[mask, "col"] = val` دائماً |
| تعويض القيم المفقودة بمتوسط كامل الجدول قبل تقسيم Train/Test | يسرّب معلومات الاختبار للتدريب (`Data Leakage`) | احسب المتوسط/الوسيط من `train` فقط ثم طبّقه على `test` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [NumPy — Absolute Basics for Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) — الدليل الرسمي المفتوح للعمل مع المصفوفات والحوسبة المتجهة في NumPy.
- [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) — المرجع الرسمي المفتوح لتنظيف الجداول والتحليل الجدولي في Pandas.

### ب) مصادر إضافية مختارة
- [NumPy Official Quickstart](https://numpy.org/doc/stable/user/quickstart.html) — المرجع السريع لفهم المصفوفات والمحاور (`axis`) وآلية التعميم (`Broadcasting`).
- [Pandas Indexing & Selecting Data (`loc` vs `iloc`)](https://pandas.pydata.org/docs/user_guide/indexing.html) — لفهم الفهرسة السليمة وتفادي `SettingWithCopyWarning`.



### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN)* — *دورة عملية في معالجة الجداول والمصفوفات عبر NumPy وPandas.*
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *تطبيقات تنظيف البيانات وتحليلها باستخدام Python.*
- [3Blue1Brown — Essence of Linear Algebra (قائمة تشغيل، 16 محاضرة)](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) *(EN)* — *حدس المتجهات والمصفوفات والتحويلات الخطية للذكاء الاصطناعي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح الدفتر التفاعلي مباشرة عبر **`Open in Colab`** (يعمل فوراً لأن `numpy` و`pandas` مثبتتان مسبقاً في Colab).
2. للتشغيل المحلي: تأكد من تثبيت `numpy` و`pandas` داخل بيئتك الافتراضية ثم نفّذ خط تنظيف الطلبات على [`examples/sample_orders.csv`](examples/sample_orders.csv):

```bash
pip install numpy pandas
python3 examples/clean_orders_pipeline.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

نظّف جدول الطلبات واحسب مؤشرات المدن في 25 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز العملي بين `loc` و`iloc` وتجنّب `SettingWithCopyWarning`.
- [ ] معرفة مواضع استبدال الحلقات بعمليات `NumPy` المتجهة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) على Colab وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../07-apis-and-json/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../09-sql-and-databases/README.md)
