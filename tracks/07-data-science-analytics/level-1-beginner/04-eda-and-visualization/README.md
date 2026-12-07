[⬅️ المحطة السابقة](../03-data-cleaning-and-profiling/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-descriptive-statistics-application/README.md)

---

# المحطة 04 — `EDA and visualization` | التحليل الاستكشافي وتصوير البيانات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/04-eda-and-visualization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — تنظيف البيانات وتوصيفها](../03-data-cleaning-and-profiling/README.md) · [وحدة التصوير البياني](../../../../00-station-zero/10-data-visualization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/eda_unicode_charts.py`](examples/eda_unicode_charts.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

**التحليل الاستكشافي للبيانات (`EDA`)** هو مرحلة اكتشاف الأنماط والتوزيعات والعلاقات والشذوذ قبل القفز إلى التوصيات أو النماذج.  
الاختيار الذكي للرسم البياني المناسب لكل نوع بيانات (أعمدة للمقارنة، مدرّج تكراري للتوزيع، خط زمني للاتجاه، مبعثر للعلاقة) يكشف فوراً ما قد تخفيه الجداول الرقمية المجمعة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ التحليل أحادي المتغير (`Univariate`) لفحص التوزيع والالتواء والفئات المهيمنة.
2. تنفيذ التحليل ثنائي المتغير (`Bivariate`) لقياس الارتباط (`Pearson r`) والمقارنة بين المجموعات.
3. اختيار نوع الرسم البياني الصحيح حسب السؤال التحليلي وتطبيق قاعدة بدء محور الأعمدة من الصفر.
4. إخراج رسوم بيانية نصية فورية (`Unicode Bar`، `Histogram`، `Sparkline`) لفحص الأنماط في أي بيئة.

---

## 3. الشرح المفاهيمي والتقني المركز

### دليل اختيار الرسم البياني حسب السؤال التحليلي

```mermaid
flowchart TD
    Q["ما هدف التحليل الاستكشافي؟"] --> C["مقارنة فئات"]
    Q --> D["فهم التوزيع"]
    Q --> T["تتبع عبر الزمن"]
    Q --> R["علاقة بين متغيرين"]
    C --> C1["Horizontal / Vertical Bar Chart<br/>(محور Y يبدأ من 0)"]
    D --> D1["Histogram / Box Plot<br/>(كشف الالتواء والفجوات)"]
    T --> T1["Line Chart / Sparkline"]
    R --> R1["Scatter Plot + Pearson r"]
```

### مصفوفة التحليل الاستكشافي السريع

| النوع | ماذا نفحص فيه؟ | المخرج القياسي |
| :--- | :--- | :--- |
| **أحادي المتغير (`Univariate`)** | التمركز، الانتشار، القمم المتعددة، القيم المتطرفة | مدرّج تكراري (`Histogram`) + مقاييس ربيعية |
| **ثنائي المتغير (`Bivariate`)** | الفروقات بين المدن أو الشرائح، والارتباط الخطي | مقارنة متوسطات المجموعات + معامل ارتباط `r` |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره المضلّل | الحل الصحيح |
| :--- | :--- | :--- |
| قص محور `Y` في مخططات الأعمدة ليبدأ من `80%` مثلاً | يجعل فرقاً بسيطاً (`2%`) يبدو كأنه تضاعف `3×`! | بدء محور الأعمدة من الصفر دائماً (`Zero-Baseline Rule`) |
| تفسير معامل الارتباط `r = 0.85` كدليل على علاقة سببية | الخلط بين التزامن والسببية قد يقود لقرار تسويقي خاطئ | اعتبار `EDA` مولّداً للفرضيات التي تُختبر لاحقاً بالتجارب |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [The Data Visualisation Catalogue](https://datavizcatalogue.com/) — فهرس مرجعي لاختيار الرسم البياني الأنسب لكل نوع بيانات وسؤال.
- [Financial Times Visual Vocabulary](https://ft-interactive.github.io/visual-vocabulary/) — تصنيف عملي للرسوم البيانية حسب العلاقة (توزيع، ترتيب، انحراف، ارتباط، تغير زمني).


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Python Data Science: EDA, A/B Testing & BI](https://www.youtube.com/watch?v=FTpmwX94_Yo) *(EN)* — *التحليل الاستكشافي EDA وبناء المخططات التفسيرية.*
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN)* — *تصوير التوزيعات والعلاقات عبر Matplotlib وSeaborn.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحلل السكربت بيانات `120` متعلماً، ويحسب معاملات ارتباط `Pearson r` دون مكتبات خارجية، ثم يرسم مخطط أعمدة أفقي ومدرّجاً تكرارياً لتوزيع ساعات الدراسة وخطاً زمنياً مصغراً (`Sparkline`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/eda_unicode_charts.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة جدول مقارنة الفئات العمرية ومصفوفة ارتباط كاملة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] القدرة على التمييز بين التحليل أحادي المتغير وثنائي المتغير.
- [ ] تجنّب قص محور الأعمدة وتفسير الارتباط على أنه سببية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/eda_unicode_charts.py`](examples/eda_unicode_charts.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-data-cleaning-and-profiling/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-descriptive-statistics-application/README.md)
