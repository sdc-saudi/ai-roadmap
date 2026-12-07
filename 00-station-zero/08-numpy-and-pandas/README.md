[⬅️ الوحدة السابقة](../07-apis-and-json/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../09-sql-and-databases/README.md)

---

# الوحدة 08 — `NumPy & Pandas` | التعامل مع المصفوفات والبيانات الجدولية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/00-station-zero/08-numpy-and-pandas/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | حسب الحاجة (`As Needed` — أساسية لمسارات `02`, `03`, `06`, `07`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) · [`examples/sample_orders.csv`](examples/sample_orders.csv) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة ولماذا يهمك هذا الموضوع؟

في الواقع العملي، البيانات لا تأتي نظيفة أبداً! ستواجه صفوفاً مكررة، قيماً مفقودة (`NaN`)، أرقاماً مخزنة كنصوص مثل `"150 SAR"`، وأوقاتاً غير موحدة.  
تمنحك **NumPy** العمليات المتجهة السريعة (`Vectorization`) التي تُبنى عليها مصفوفات التعلّم العميق وحسابات التشابه (`Cosine Similarity`)، بينما تمنحك **Pandas** أدوات تنظيف وتجميع الجداول (`DataFrames`) لتحويل البيانات الفوضوية إلى مدخلات نظيفة جاهزة للتحليل والنماذج.

---

## 2. أهداف التعلم (Learning Objectives)

بنهاية هذه الوحدة ستكون قادراً على:

1. تطبيق العمليات المتجهة (`Vectorization` و`Broadcasting`) في `NumPy` بدلاً من حلقات `for` البطيئة.
2. فحص أشكال المصفوفات (`shape`, `dtype`, `axis`) وحساب التشابه الجيبي (`Cosine Similarity`) بين المتجهات.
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
| **`Pandas`** | `DataFrame` (جداول بأعمدة متعددة الأنواع) | استكشاف البيانات، التنظيف، والـ Joins | تحضير بيانات العملاء قبل تدريب `XGBoost` |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الخفي | الحل الصحيح |
| :--- | :--- | :--- |
| استخدام `for row in df.iterrows()` على آلاف الصفوف | بطء شديد يصل لـ 100× مقارنة بالعمليات المتجهة | استبدله بعمليات `NumPy`/`Pandas` المتجهة |
| تعديل شريحة من الجدول مباشرة: `df[df.x > 0]["y"] = 1` | يطلق `SettingWithCopyWarning` وقد لا يُحفظ التعديل! | استخدم `.copy()` أو `.loc[mask, "col"] = val` دائماً |
| تعويض القيم المفقودة بمتوسط كامل الجدول قبل تقسيم Train/Test | يسرّب معلومات الاختبار للتدريب (`Data Leakage`) | احسب المتوسط/الوسيط من `train` فقط ثم طبّقه على `test` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المرجع المعتمد في خريطة SDC (PDF)
- [Kaggle Learn — Pandas & Data Micro-Courses](https://www.kaggle.com/learn) — دروس قصيرة وتفاعلية ممتازة لـ Pandas وتنظيف البيانات.

### ب) مصادر مركزة خاصة بهذه الوحدة
- [NumPy Official Quickstart](https://numpy.org/doc/stable/user/quickstart.html) — المرجع السريع لفهم المصفوفات والمحاور (`axis`) والـ Broadcasting.
- [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) — جولة عملية رسمية على أهم أوامر اختيار وتجميع البيانات.
- [Pandas Indexing & Selecting Data (`loc` vs `iloc`)](https://pandas.pydata.org/docs/user_guide/indexing.html) — لفهم الفهرسة السليمة وتفادي `SettingWithCopyWarning`.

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

- [ ] أعرف الفرق العملي بين `loc` و`iloc` وتجنّب `SettingWithCopyWarning`.
- [ ] أفهم متى أستبدل الحلقات بعمليات `NumPy` المتجهة.
- [ ] شغّلت [`notebook.ipynb`](notebook.ipynb) على Colab وأتممت [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../07-apis-and-json/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../09-sql-and-databases/README.md)
