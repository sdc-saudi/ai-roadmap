[⬅️ المحطة السابقة](../../level-1-beginner/05-descriptive-statistics-application/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-experiment-design-and-ab-testing/README.md)

---

# المحطة 06 — `Dashboard design and BI` | تصميم لوحات المؤشرات وذكاء الأعمال (BI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/06-dashboard-design-and-bi/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 05 — تطبيق الإحصاء الوصفي](../../level-1-beginner/05-descriptive-statistics-application/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/bi_kpi_dashboard_engine.py`](examples/bi_kpi_dashboard_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

لوحة المؤشرات الناجحة ليست «معرض رسوم مزدحم» يضع 25 رقماً في شاشة واحدة، بل **أداة قرار سريعة** تجيب عن ثلاثة أسئلة خلال 10 ثوانٍ: *أين نحن مقارنة بالهدف؟ ما الذي تغير مقارنة بالفترة السابقة؟ وأين نحتاج إلى تدخل فوري؟*  
يتبع التصميم الاحترافي في ذكاء الأعمال (`BI`) **التدرج البصري الهرمي (`Visual Hierarchy`)**: بطاقات تنفيذية محدودة في الأعلى (`3–5 KPI Cards`)، تليها رسوم الاتجاهات، ثم جداول التفصيل حسب المنطقة أو القناة (`Drill-down`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم **التسلسل الهرمي للمعلومات (`Above the Fold -> Trends -> Drill-down`)** بما لا يتجاوز 5 مؤشرات رئيسية في الصف الأول.
2. بناء بطاقات KPI تعرض دائماً القيمة الفعلية مع سياق مزدوج: المقارنة بالهدف (`Target`) والمقارنة بالفترة السابقة (`MoM / YoY`).
3. إعداد **قواعد تنبيه ملونة (`GREEN / AMBER / RED`)** تحول اللوحة من عرض سلبي إلى نظام إنذار مبكر.
4. تجنّب تجميع النسب الخاطئ (`Averaging Percentages`) عند تجميع اللوحات عبر المناطق والقنوات.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية التدرج الهرمي للوحة ذكاء الأعمال (BI Hierarchy)

```mermaid
flowchart TD
    L1["1. Executive Hero Row (3-5 KPI Cards)<br/>Actual vs Target vs Prior + RAG Status"] --> L2["2. Trend & Drivers<br/>Weekly / Monthly Trajectory"]
    L2 --> L3["3. Granular Slice & Drill-Down<br/>Region × Channel Table + Alerts"]
```

### قواعد تصميم بطاقات المؤشرات التنفيذية

| العنصر | الممارسة القياسية | السبب العملي |
| :--- | :--- | :--- |
| **السياق المزدوج** | عرض `Actual` + `Target` + `Delta % vs Prior` | الرقم المجرد (`482K SAR`) بلا معنى دون مقارنة |
| **عتبات الحالة (`RAG`)** | `GREEN` عند التحقق، `AMBER` ضمن هامش التسامح، `RED` عند التجاوز | توجيه عين المدير فوراً للمؤشر المتعثر (`Monthly Logo Churn`) |
| **حساب النسب عند التجميع** | جمع البسط والمقام أولاً ثم القسمة (`SUM(churned) / SUM(accounts)`) | تجنّب أخذ متوسط النسب المئوية غير المرجح عبر المدن |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| حشر 15–20 مؤشراً ورسماً ثلاثي الأبعاد في صفحة واحدة | يشوش متخذ القرار ويصعب تحديد الأولوية | حصر الصف الأول في `<= 5` بطاقات ونقل التفاصيل إلى جدول `Drill-down` |
| حساب متوسط نسب التحويل أو معدل التسرّب (`Churn`) لكل مدينة بالجمع والقسمة على عدد المدن | تُعامَل مدينة فيها 10 عملاء كمدينة فيها 1,000 عميل | حساب النسبة من مجاميع المقام والبسط المجمّعة (`Weighted Ratio`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Microsoft Learn — Power BI Fundamentals](https://learn.microsoft.com/en-us/power-bi/fundamentals/power-bi-overview) — المفاهيم الأساسية لبناء لوحات ذكاء الأعمال والنماذج الدلالية.
- [Storytelling with Data — Dashboard Design Tips](https://www.storytellingwithdata.com/) — مبادئ تقليل الفوضى البصرية وتعزيز الوضوح في لوحات القرار.


### ج) شروحات فيديو مختارة (YouTube)
- [Data Science بالعربي — كورس تحليل البيانات وشرح Power BI](https://www.youtube.com/watch?v=VycnrG3iweY) *(عربي)* — *شرح عربي متكامل لتصميم لوحات مؤشرات Power BI.*
- [أحمد الدسوقي — Power BI وPower Query والمشاريع العملية](https://www.youtube.com/watch?v=LuUU5SiB2XU) *(عربي)* — *بناء تقارير ولوحات أعمال احترافية باستخدام Power Query.*
- [ProgrammingKnowledge — Learn Microsoft Power BI in One Video](https://www.youtube.com/watch?v=4igq44jaWS8) *(EN)* — *تطبيق سريع وشامل على بناء لوحة مؤشرات في Power BI.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت محرك لوحة مؤشرات BI يفرض قاعدة حد البطاقات العليا (`<= 5`)، ويحسب حالة كل مؤشر (`GREEN/AMBER/RED`) بناءً على اتجاه الأفضلية (أعلى أم أقل)، ثم ينتج جدول شرائح المناطق بأسلوب النسبة الموزونة الصحيح.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/bi_kpi_dashboard_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تصفية القنوات وحساب نسبة تحقيق الهدف (`Attainment %`) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] الالتزام بهرم المعلومات: بطاقات مركزة -> اتجاهات -> تفاصيل الشرائح.
- [ ] حساب النسب عند التجميع من مجموع البسط على مجموع المقام لا متوسط النسب.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/bi_kpi_dashboard_engine.py`](examples/bi_kpi_dashboard_engine.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-descriptive-statistics-application/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-experiment-design-and-ab-testing/README.md)
