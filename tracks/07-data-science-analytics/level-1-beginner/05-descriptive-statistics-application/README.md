[⬅️ المحطة السابقة](../04-eda-and-visualization/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-eda-report-and-dashboard/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-dashboard-design-and-bi/README.md)

---

# المحطة 05 — `Descriptive statistics application` | تطبيق الإحصاء الوصفي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/05-descriptive-statistics-application/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — التحليل الاستكشافي وتصوير البيانات](../04-eda-and-visualization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/descriptive_stats_and_simpson.py`](examples/descriptive_stats_and_simpson.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الاعتماد الأعمى على **المتوسط الحسابي (`Mean`)** وحده في بيانات الأعمال الحقيقية—كقيم الفواتير أو رواتب العملاء أو أزمنة التوصيل—يؤدي إلى تقارير مشوّهة لأن التوزيعات غالباً **ملتوية لليمين (`Right-Skewed`)**.  
يتكامل **الوسيط (`Median`) والمدى الربيعي (`IQR`) والانحراف المطلق الوسيط (`MAD`)** لحماية القرار من القيم المتطرفة، كما ينقذ التجزئة التفصيلية (`Segmentation`) المحلل من الوقوع في **مفارقة سمبسون (`Simpson's Paradox`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب مقاييس النزعة المركزية (`Mean`، `Trimmed Mean`، `Median`) والتشتت (`Std Dev`، `IQR`، `MAD`، `P90`) في بايثون.
2. اختيار المقياس الوصفي المقاوم للتشوه عند وجود ذيول طويلة أو عقود ضخمة.
3. كشف وتفسير **مفارقة سمبسون (`Simpson's Paradox`)** عندما ينعكس الترتيب الإجمالي عند تجميع شرائح غير متكافئة.
4. كتابة تقارير وصفية تجمع دائماً بين قياس المركز وقياس التشتت وعدد العينة (`N`).

---

## 3. الشرح المفاهيمي والتقني المركز

### متى نختار المتوسط مقابل الوسيط؟

```mermaid
flowchart TD
    DATA["فحص شكل التوزيع عبر Histogram"] --> SYM{"متماثل وقريب من الطبيعي؟"}
    SYM -- "نعم" --> MEAN["Mean + Standard Deviation"]
    SYM -- "لا (ملتوي / به قيم متطرفة)" --> MED["Median + IQR + P90"]
    MED --> SEG["تقسيم عبر الشرائح لكشف Simpson's Paradox"]
```

### مقارنة المقاييس الكلاسيكية والمقاومة للتشوه (`Robust Statistics`)

| المقياس | الحساسية للشواذ | متى يتألق في الأعمال؟ |
| :--- | :---: | :--- |
| `Mean` + `Std Dev` | عالية جداً | قياسات متماثلة مثل أوزان التعبئة أو درجات اختبارات متوازنة |
| `Median` + `IQR` | منخفضة (مقاوم) | قيمة سلة المشتريات، الرواتب، زمن الاستجابة، ومدة الشحن |
| `P90` / `P99` | يركز على الذيل | اتفاقيات مستوى الخدمة (`SLAs`) لقياس أسوأ تجربة يعيشها العملاء |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| ذكر المتوسط الحسابي لقيمة الطلب (`AOV`) دون الوسيط | يعطي قيمة مبالغاً فيها بمقدار `3×` بسبب صفقتين حكوميتين | عرض `Median` و`IQR` و`P90` بجانب المتوسط الإجمالي |
| مقارنة حملتين بإجمالي التحويل فقط دون وزن الشرائح | ترجيح الحملة الأسوأ داخل كل شريحة (`Simpson's Paradox`) | حساب المعدلات لكل شريحة أولاً ثم التوحيد بالوزن المرجعي |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [NIST Engineering Statistics Handbook — EDA Measures](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35.htm) — المرجع الإحصائي التطبيقي لمقاييس التمركز والتشتت والالتواء.
- [Python `statistics` Module Documentation](https://docs.python.org/3/library/statistics.html) — توثيق دوال الإحصاء المدمجة في Python 3.12 (`mean`، `median`، `stdev`، `quantiles`).


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Statistics Full University Course](https://www.youtube.com/watch?v=xxpc-HPKN28) *(EN)* — *دورة جامعية متكاملة في الإحصاء الوصفي والمقاييس الإحصائية.*
- [StatQuest — p-values: Meaning & Interpretation](https://www.youtube.com/watch?v=vemZtEM63GY) *(EN)* — *فهم التباين والتوزيعات وتفسير الأرقام دون تضليل.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن السكربت المقاييس الكلاسيكية والمقاومة للشواذ على فواتير ملتوية، ثم يثبت حسابياً مفارقة سمبسون حيث تتفوق الحملة `A` على `B` داخل شريحة الشركات وداخل شريحة الأفراد بينما تتفوق `B` في المجموع الكلي!

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/descriptive_stats_and_simpson.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب المتوسط المرجح المتوازن (`Weighted Rate`) لحل مفارقة سمبسون (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] القدرة على حساب `Median` و`IQR` و`MAD` و`P90` وتفسير الفرق عن `Mean`.
- [ ] فحص الشرائح قبل إصدار أي حكم نهائي لتجنّب مفارقة سمبسون.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/descriptive_stats_and_simpson.py`](examples/descriptive_stats_and_simpson.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../04-eda-and-visualization/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-eda-report-and-dashboard/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-dashboard-design-and-bi/README.md)
