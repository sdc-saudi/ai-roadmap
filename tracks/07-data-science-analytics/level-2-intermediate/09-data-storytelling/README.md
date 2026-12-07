[⬅️ المحطة السابقة](../08-statistical-inference-application/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-analytical-project-workflow/README.md)

---

# المحطة 09 — `Data storytelling` | سرد القصص بالبيانات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/09-data-storytelling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — تطبيق الاستدلال الإحصائي](../08-statistical-inference-application/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/scqa_narrative_builder.py`](examples/scqa_narrative_builder.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أقوى تحليل إحصائي يفقد قيمته إذا دُفن في تقرير سردي طويل يبدأ بخطوات تنظيف البيانات وينتهي بالتوصية في الصفحة الأخيرة!  
يركز **سرد القصص بالبيانات (`Data Storytelling`)** على تقديم **الخلاصة أولاً (`BLUF` ومبدأ الهرم `Pyramid Principle`)**، وهيكلة العرض وفق إطار **`SCQA` (الوضع، التعقيد، السؤال، الإجابة)** مع استبدال العناوين الوصفية الجامدة بـ **عناوين قرار رقمية (`Action Titles`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. هيكلة الملخص التنفيذي وفق إطار **`SCQA`** ووضع التوصية والقرار في السطر الأول (`Answer First`).
2. تحويل عناوين الشرائح والرسوم من تسميات سلبية (`Q3 Churn`) إلى عناوين عمل رقمية (`Action Titles`).
3. ترتيب الأدلة والركائز الداعمة تنازلياً حسب الأثر المالي وقوة الدليل الإحصائي.
4. تطويع مستوى التفصيل التقني بحسب الجمهور (قيادة تنفيذية مقابل فريق منتج أو هندسة).

---

## 3. الشرح المفاهيمي والتقني المركز

### هرم مينتو وإطار SCQA في تقارير التحليل

```mermaid
flowchart TD
    S["Situation: السياق المتفق عليه (64% من الإيراد من الشركات)"] --> C["Complication: الخلل المكتشف (هبوط الاحتفاظ إلى 91%)"]
    C --> Q["Question: ما السبب الجذري وما الحل الأعلى عائداً؟"]
    Q --> A["Answer / BLUF: التوصية الأولى والأثر المالي"]
    A --> P1["ركيزة 1: العائق الأعلى أثراً (420 ألف ريال)"]
    A --> P2["ركيزة 2: التحسين الداعم (85 ألف ريال)"]
```

### تحويل العناوين السلبية إلى عناوين عمل (`Action Titles`)

| العنوان الضعيف (الوصفي) | العنوان القوي (القرار والأثر) | لماذا نجح؟ |
| :--- | :--- | :--- |
| `Q3 Churn Analysis` | `Guided enterprise onboarding recovers SAR 420k/yr by cutting Day-14 churn by 35%` | يختصر المشكلة والأثر المالي والتوصية في سطر واحد |
| `Conversion by Channel` | `Organic search converts at 2.4x paid ads with 40% lower CAC` | يكشف الاستنتاج المقارن فوراً دون إجبار القارئ على التخمين |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| سرد التحليل بالترتيب الزمني للعمل («نظفنا الجدول ثم رسمنا...») | يفقد القياديون اهتمامهم قبل الوصول إلى التوصية | البدء بالإجابة والأثر المالي ثم عرض الدليل بالترتيب الهرمي |
| وضع 4 ألوان عشوائية في الرسم البياني الواحد | يشتت انتباه القارئ عن النقطة المحورية | استخدام اللون الرمادي للسياق ولون واحد بارز للقصة الأساسية فقط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Storytelling with Data — Official Blog & Guides](https://www.storytellingwithdata.com/blog) — مقالات وأمثلة عملية في تحويل الرسوم البيانية المزدحمة إلى قصص تنفيذية واضحة.
- [Data Visualization Society — Nightingale](https://www.datavisualizationsociety.org/) — ممارسات مجتمع تصوير البيانات في الوضوح البصري والسرد القائم على الأدلة.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *تحويل مخرجات التحليل إلى سرد واضح ومقنع لأصحاب القرار.*
- [freeCodeCamp.org — Microsoft Power Platform & BI Fundamentals](https://www.youtube.com/watch?v=ZTPcRWK0ytE) *(EN)* — *عرض الرؤى البيانية والتقارير التفاعلية بوضوح تنفيذي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يفحص السكربت جودة عناوين الشرائح ويميز بين العنوان الوصفي وعنوان القرار (`Action Title`)، ثم يولّد ملخصاً تنفيذياً منظماً وفق `SCQA` ومبدأ الهرم مع ترتيب الأدلة حسب الأثر السنوي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/scqa_narrative_builder.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إعادة كتابة 3 عناوين سلبية وإضافة فقرة المخاطر والثقة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] استخدام إطار `SCQA` وتقديم الإجابة والتوصية في مطلع التقرير.
- [ ] كتابة عناوين عمل تحتوي على الفعل والأثر الرقمي في كل رسم وشريحة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/scqa_narrative_builder.py`](examples/scqa_narrative_builder.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-statistical-inference-application/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-analytical-project-workflow/README.md)
