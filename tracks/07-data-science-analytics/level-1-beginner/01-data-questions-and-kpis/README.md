[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-sql-analytics/README.md)

---

# المحطة 01 — `Data questions and KPIs` | صياغة أسئلة البيانات ومؤشرات الأداء (KPIs)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/01-data-questions-and-kpis/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python or SQL` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/kpi_tree_builder.py`](examples/kpi_tree_builder.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المحلل المحترف لا يبدأ بفتح ملف البيانات والبحث العشوائي عن رسوم جميلة؛ بل يبدأ بتحويل مشكلة العمل الغامضة إلى **سؤال تحليلي قابل للقياس** ومؤشرات أداء واضحة (**KPIs**).  
الخلط بين مقاييس الغرور (`Vanity Metrics` مثل إجمالي الزيارات المتراكمة) والمؤشرات المحركة للقرار مثل **مقياس نجم الشمال (`North Star Metric`)** و**المؤشرات الوقائية (`Guardrail Metrics`)** يؤدي غالباً إلى تحسين أرقام ظاهرية على حساب تجربة العميل أو الربحية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحويل الأسئلة الإدارية العامة إلى أسئلة تحليلية محددة النطاق والزمن (`Decision-Focused Questions`).
2. بناء **شجرة مؤشرات الأداء (`KPI Driver Tree`)** لربط الإيراد النهائي بعوامل التحويل القابلة للتأثير.
3. التمييز العملي بين **المؤشرات القائدة (`Leading`)** و**المؤشرات اللاحقة (`Lagging`)** واختيار مؤشر وقائي (`Guardrail`).
4. محاكاة أثر سيناريوهات التحسين المختلفة وتقييمها مقابل عتبات المخاطر.

---

## 3. الشرح المفاهيمي والتقني المركز

### شجرة مؤشرات الأداء ومؤشر نجم الشمال (`KPI Driver Tree`)

```mermaid
flowchart LR
    NSM["North Star: Weekly Paying Teams"] --> V["Visitors (25k)"]
    NSM --> SR["Signup Rate (12%)"]
    NSM --> ACT["Activation Rate (38% - Leading)"]
    NSM --> CONV["Paid Conversion (40%)"]
    REV["Net MRR (SAR)"] --> NSM
    REV --> ARPA["ARPA (320 SAR)"]
    REV --> GUARD["Guardrail: Refund Rate <= 4%"]
```

### مقارنة أنواع المؤشرات في مشاريع التحليل

| نوع المؤشر | الدور في القرار | مثال تطبيقي |
| :--- | :--- | :--- |
| **مقياس نجم الشمال (`North Star`)** | يعكس القيمة الحقيقية التي يحصل عليها العميل وتنعكس على النمو | عدد الفرق النشطة المدفوعة أسبوعياً |
| **مؤشر قائد (`Leading`)** | يتنبأ مبكراً بحركة الهدف ويمكن لفريق المنتج التأثير فيه سريعاً | نسبة إكمال الإعداد الأولي خلال 7 أيام |
| **مؤشر لاحق (`Lagging`)** | يقيس النتيجة النهائية بعد فوات الأوان لتعديل الحملة الحالية | صافي الإيراد الشهري المتكرر (`Net MRR`) |
| **مؤشر وقائي (`Guardrail`)** | يمنع تعظيم رقم واحد عبر تدمير الجودة أو الهوامش | معدل الاسترجاع (`Refund Rate`) وزمن الاستجابة |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره على العمل | الحل الصحيح |
| :--- | :--- | :--- |
| الاعتماد على `Vanity Metrics` مثل إجمالي المسجلين منذ التأسيس | يعطي انطباعاً زائفاً بالنمو رغم تراجع النشاط الفعلي | تتبع النشطين فعلياً ضمن نافذة زمنية محددة (`WAU / MAU`) |
| إطلاق مبادرة بزيادة التحويل دون مؤشر وقائي (`Guardrail`) | ترتفع المبيعات قصيرة المدى ثم تنفجر طلبات الاسترجاع والدعم | ربط كل هدف تحويل بحد أقصى لمعدل الإرجاع أو الشكاوى |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Amplitude — North Star Playbook](https://amplitude.com/books/north-star) — مرجع عملي متعمق لتصميم مقياس نجم الشمال وشجرة المؤشرات المغذية له.
- [Microsoft Learn — Power BI & KPI Modeling](https://learn.microsoft.com/en-us/training/powerplatform/power-bi) — أساسيات ربط أهداف الأعمال بمقاييس قابلة للقياس في التقارير ولوحات المؤشرات.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *صياغة أسئلة الأعمال وتفكيك مؤشرات الأداء في المعسكر الكامل.*
- [Data Science بالعربي — كورس تحليل البيانات وشرح Power BI](https://www.youtube.com/watch?v=VycnrG3iweY) *(عربي)* — *فهم مؤشرات الأداء من منظور محلل البيانات باللغة العربية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي التطبيق شجرة مؤشرات أداء متكاملة (`KPI Driver Tree`) لمنصة اشتراكات، ويحسب صافي الإيراد الشهري المتكرر، ثم يقارن مبادرتين مع التحقق التلقائي من المؤشر الوقائي (`Refund Rate <= 4%`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/kpi_tree_builder.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مؤشر صافي الاحتفاظ وإعادة ترتيب أولوية الرافعات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] القدرة على صياغة سؤال تحليلي محدد بمالك واضح ووحدة قياس وإطار زمني.
- [ ] التمييز بين المؤشر القائد واللاحق والوقائي وبناء شجرة اشتقاق رقمية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/kpi_tree_builder.py`](examples/kpi_tree_builder.py) وإتمام [`assignment.md`](assignment.md).

---

[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-sql-analytics/README.md)
