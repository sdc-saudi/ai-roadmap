[⬅️ المحطة السابقة](../02-sql-analytics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-eda-and-visualization/README.md)

---

# المحطة 03 — `Data cleaning and profiling` | تنظيف البيانات وتوصيفها

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/03-data-cleaning-and-profiling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — التحليل باستخدام SQL](../02-sql-analytics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/data_cleaner_profiler.py`](examples/data_cleaner_profiler.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

القاعدة الذهبية في علم البيانات هي **«المدخلات المشوّهة تُنتج قرارات مضللة» (`Garbage In, Garbage Out`)**.  
قبل حساب أي متوسط أو رسم أي لوحة، يجب **توصيف البيانات (`Data Profiling`)** لكشف نسب القيم المفقودة، التكرارات، تباين تنسيقات التواريخ والمدن، والكميات السالبة؛ ثم تمريرها عبر خط تنظيف حتمي يعزل السجلات التالفة في سلة حجر (`Quarantine`) بدلاً من حذفها صامتاً.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء ملخص توصيف (`Data Profile`) يقيس نسب القيم المفقودة والتكرارات والأخطاء البنيوية قبل التعديل.
2. توحيد الأنواع (`Type Coercion`) وتواريخ معيار `ISO` (`YYYY-MM-DD`) وتنظيف نصوص العملات والفواصل.
3. تطبيق **إزالة التكرار الحتمية (`Deterministic Deduplication`)** وعزل السجلات الشاذة منطقياً في `Quarantine`.
4. رصد القيم المتطرفة عبر قاعدة المدى الربيعي (`IQR`) ووسمها (`Flagging`) بدلاً من حذف صفقات كبار العملاء دون مراجعة.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط أنابيب التوصيف والتنظيف المنضبط

```mermaid
flowchart LR
    RAW["Raw CSV Rows"] --> PROF["1. Profile<br/>Nulls + Duplicates"]
    PROF --> DEDUP["2. Deduplicate<br/>Latest Record Wins"]
    DEDUP --> COERCE["3. Normalize Dates, Numbers & City"]
    COERCE --> GATE{"Valid Schema & qty > 0?"}
    GATE -- "No" --> QUAR["Quarantine Log<br/>(Audit Trail)"]
    GATE -- "Yes" --> IQR["4. Flag IQR Outliers<br/>(Keep Visible)"]
```

### قرار التعامل مع المشكلات الشائعة

| المشكلة في البيانات | الأسلوب الخاطئ | الأسلوب الهندسي الصحيح |
| :--- | :--- | :--- |
| سجل بكمية `-1` أو سعر `N/A` | حذفه صامتاً دون تسجيل | نقله إلى `quarantine` مع ذكر `reason` للمراجعة الهندسية |
| طلب بقيمة `9,800 SAR` (عميل مؤسسة) | حذفه كأنه خطأ مطبعي | وسمه بالقيمة `is_outlier=True` وعرض التقارير مع وبدون القيم الشاذة |
| تكرار نفس `order_id` مرتين | جمع السطرين معاً في الإيراد | تحديد قاعدة واضحة (`Latest Wins` أو `First Valid`) وتوثيقها |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| استبدال كل القيم المفقودة بالصفر (`fillna(0)`) | يخفض المتوسط ويُظهر انخفاضاً وهمياً في المبيعات | التمييز بين الصفر الحقيقي والقيمة المفقودة وتوثيق نسبة المفقود |
| عدم توحيد حالة الأحرف والمسافات (`"riyadh"` و`"RIYADH"`) | تنقسم المدينة إلى صفين منفصلين في التقارير | تطبيع النصوص عبر `.strip().title()` قبل التجميع |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Python `csv` & `datetime` Official Documentation](https://docs.python.org/3/library/csv.html) — المرجع القياسي لقراءة الملفات الجدولية وتحليل التواريخ في Python.
- [Kaggle Learn — Data Cleaning](https://www.kaggle.com/learn/data-cleaning) — تطبيقات عملية في معالجة القيم المفقودة، وتوحيد التواريخ، واكتشاف التناقضات.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Data Analysis with Python (NumPy, Pandas, Matplotlib)](https://www.youtube.com/watch?v=r-uOLxNrNk8) *(EN)* — *تنظيف القيم الشاذة والمفقودة وفحص جودة البيانات ببايثون.*
- [Alex The Analyst — Ultimate Data Analyst Bootcamp](https://www.youtube.com/watch?v=wQQR60KtnFY) *(EN)* — *منهجية تنظيف وتوحيد جداول البيانات قبل التحليل.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يعمل السكربت على بيانات طلبات غير منظفة (تحتوي على تكرار، تواريخ مختلطة، عملات، `N/A`، كمية سالبة، وقيمة متطرفة)، وينفّذ التوصيف قبل التنظيف ثم الحجر الصحي للسجلات الفاسدة ووسم القيم الشاذة بطريقة المدى الربيعي (`IQR`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/data_cleaner_profiler.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص حداثة التاريخ وإعادة حساب التقرير دون القيم الشاذة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] القدرة على قياس جودة البيانات قبل وبعد التنظيف بالأرقام.
- [ ] الفصل بين عزل الأخطاء المنطقية (`Quarantine`) ووسم القيم المتطرفة (`Outlier Flagging`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/data_cleaner_profiler.py`](examples/data_cleaner_profiler.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-sql-analytics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-eda-and-visualization/README.md)
