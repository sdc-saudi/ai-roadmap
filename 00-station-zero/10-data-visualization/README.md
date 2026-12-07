[⬅️ الوحدة السابقة](../09-sql-and-databases/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [🗺️ اختر مسارك التخصصي](../../README.md#جدول-المسارات-الثمانية)

---

# الوحدة 10 — `Data visualization` | تصوير البيانات وسردها بصرياً

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/00-station-zero/10-data-visualization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | حسب الحاجة (`As Needed` — أساسية لمسارات `02` و`07`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook` عبر `Matplotlib`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 08 — NumPy & Pandas](../08-numpy-and-pandas/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) + [`examples/chart_makeover.py`](examples/chart_makeover.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

نادراً ما تقنع الجداول الرقمية وحدها صانع القرار أو تكشف شذوذاً خفياً بنظرة سريعة؛ بينما يكشف الرسم البياني المناسب **انحراف البيانات**، **مقارنة النماذج**، أو **مشكلة فرط التكيف (`Overfitting`)** في لحظة.  
توضح هذه الوحدة قواعد اختيار المخطط الأنسب لكل سؤال تحليلي، مع استخدام واجهة الكائنات النظيفة في `Matplotlib` (`fig, ax = plt.subplots()`) لإخراج رسومات احترافية واضحة الوحدات والعناوين.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. اختيار المخطط الصحيح لكل حالة بيانات (مقارنة فئات، تطور زمني، توزيع، أو علاقة متغيرين).
2. كتابة كود رسومات نظيف باستخدام **Object-Oriented Matplotlib API** (`fig, ax`).
3. تحويل رسم مزدحم ومضلل إلى رسم تنفيذي واضح (**Before vs After Makeover**).
4. تجنّب الأخطاء التضليلية الشائعة (مثل قص محور الصادات `Truncated Y-axis` في الأعمدة، أو غياب الوحدات).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) جدول اختيار الرسم المناسب (Chart Selection Cheat Sheet)

| سؤالك التحليلي | الرسم الأنسب | مثال في مشاريع الذكاء الاصطناعي |
| :--- | :--- | :--- |
| مقارنة فئات أو نماذج | **Sorted Horizontal Bar** | مقارنة دقة `F1-Score` بين 4 نماذج |
| تغير عبر الزمن أو الحقب | **Line Chart** | منحنى خسارة التدريب مقابل التحقق (`Train vs Val Loss`) |
| شكل وتشتت التوزيع | **Histogram / Boxplot** | توزيع زمن الاستجابة (`Latency ms`) لواجهة البرمجة (API) |
| العلاقة بين متغيرين رقميين | **Scatter Plot** | المقايضة بين دقة النموذج وتكلفة الاستدلال |
| مصفوفة أخطاء أو ارتباط | **Heatmap** | `Confusion Matrix` أو مصفوفة تشابه |

### ب) القاعدة البرمجية في `Matplotlib`: استخدم `fig, ax` دائماً

```python
fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
ax.barh(models, scores, color="#145A46")
ax.set_title("Model F1 Benchmark (Higher is Better)")
ax.set_xlabel("F1 Score")
ax.spines[["top", "right"]].set_visible(False)
```

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | كيف يضلل القارئ؟ | التصرف الصحيح |
| :--- | :--- | :--- |
| البدء من `0.85` على محور Y في Bar Chart | يضخّم فرقاً بسيطاً (`0.88 vs 0.90`) وكأنه الضعف! | اجعل قاعدة الأعمدة `0` دائماً أو استخدم Dot/Slope chart |
| استخدام المخطط الدائري (`Pie Chart`) لأكثر من 4 فئات | يستحيل على العين مقارنة الزوايا المتقاربة | استبدله بمخطط أعمدة أفقية مرتب تنازلياً |
| نسيان الوحدات والعنوان الواضح | لا يعرف القارئ هل الرقم ثانية أم ميلي ثانية أم ريال | اكتب الوحدة في العنوان أو محور الإحداثيات دائماً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المرجع الأساسي
- [Kaggle Learn — Data Visualization](https://www.kaggle.com/learn) — مساق تفاعلي قصير ومباشر في التصوير البياني وتفسيره.

### ب) مصادر إضافية مختارة
- [Matplotlib Official Tutorials (Pyplot vs Object-Oriented API)](https://matplotlib.org/stable/tutorials/index.html) — المرجع الرسمي لفهم `Figure` و`Axes` والتخصيص الدقيق.
- [From Data to Viz](https://www.data-to-viz.com/) — شجرة قرار تفاعلية تساعدك على اختيار الرسم المناسب وتفادي الأخطاء البصرية.
- [Matplotlib Cheatsheets & Handouts](https://matplotlib.org/cheatsheets/) — أوراق مرجعية مختصرة قابلة للطباعة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN)* — *رسم المخططات التحليلية باستخدام Matplotlib وSeaborn.*
- [Data Science بالعربي — كورس تحليل البيانات وشرح Power BI](https://www.youtube.com/watch?v=VycnrG3iweY) *(عربي)* — *مبادئ اختيار الرسم البياني المناسب وتجنب تضليل المؤشرات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح الدفتر التفاعلي عبر **`Open in Colab`** لرسم اللوحات الأربع الأساسية وتطبيق تمرين **Before vs After Makeover** بألوان هوية SDC.
2. محلياً (بعد تثبيت `matplotlib` و`numpy`)، يمكنك تشغيل السكربت [`examples/chart_makeover.py`](examples/chart_makeover.py) الذي ينتج مقارنة بصرية جاهزة كملف صورة:

```bash
pip install matplotlib numpy
python3 examples/chart_makeover.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

أنشئ لوحة مقارنة ثنائية (`1×2 Subplots`) لمشروع نماذج مع تسميات واضحة في 25 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] اختيار الرسم البياني المناسب لكل نوع سؤال تحليلي.
- [ ] كتابة رسومات `Matplotlib` بأسلوب `fig, ax = plt.subplots()` مع ضبط الحدود والوحدات.
- [ ] استكمال الوحدات المطلوبة من **محطة صفر** والجاهزية للانتقال إلى [**المسارات التخصصية الثمانية**](../../README.md#جدول-المسارات-الثمانية).

---

[⬅️ الوحدة السابقة](../09-sql-and-databases/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [🗺️ اختر مسارك التخصصي](../../README.md#جدول-المسارات-الثمانية)
