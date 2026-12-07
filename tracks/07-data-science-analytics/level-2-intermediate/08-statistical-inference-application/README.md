[⬅️ المحطة السابقة](../07-experiment-design-and-ab-testing/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-data-storytelling/README.md)

---

# المحطة 08 — `Statistical inference application` | تطبيق الاستدلال الإحصائي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/08-statistical-inference-application/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — تصميم التجارب واختبارات A/B](../07-experiment-design-and-ab-testing/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/inference_and_bootstrap.py`](examples/inference_and_bootstrap.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الفرق الظاهري بين مجموعتين (`+1.6%` أو `+45 SAR`) قد يكون مجرد ضوضاء عشوائية في العينة وليس أثراً حقيقياً للميزة.  
يتيح **الاستدلال الإحصائي التطبيقي** التمييز العلمي بين الإشارة والضوضاء عبر اختيار الاختبار الملائم: **اختبار Z للنسبتين** لمعدلات التحويل، **اختبار Welch t-test** للمتوسطات غير متساوية التباين، و**إعادة المعاينة بطريقة `Bootstrap`** عند التواء التوزيعات، مع **فترة الثقة `95% CI`** وتصحيح تعدد الاختبارات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ **اختبار `Z` لنسبتين (`Two-Proportion Z-test`)** مع حساب قيمة `p-value` وفترة الثقة `95%` للأثر.
2. تطبيق **اختبار Welch's t-test** لمقارنة الإيرادات أو الأرقام المستمرة دون افتراض تساوي التباين.
3. استخدام **طريقة `Bootstrap` الحتمية** لبناء فترات ثقة للوسيط (`Median`) أو الفواتير الملتوية دون افتراضات طبيعية.
4. حماية التجارب متعددة الشرائح من التضخم الاحتمالي للأخطاء عبر تصحيح **`Holm-Bonferroni`**.

---

## 3. الشرح المفاهيمي والتقني المركز

### خريطة اختيار الاختبار الإحصائي الصحيح

```mermaid
flowchart TD
    M["نوع المقياس الرئيسي"] --> BIN["نسبة تحويل ثنائية (0/1)<br/>Conversion Rate"]
    M --> CONT["مقياس مستمر<br/>Revenue / Latency"]
    BIN --> Z["Two-Proportion Z-Test + 95% CI"]
    CONT --> SK{"توزيع شديد الالتواء<br/>أو نقارن Median؟"}
    SK -- "لا (أو N كبير للمتوسط Mean)" --> WT["Welch Two-Sample t-Test"]
    SK -- "نعم" --> BOOT["Deterministic Bootstrap 95% CI"]
    Z --> MULT["اختبار شرائح متعددة؟ -> Holm-Bonferroni"]
    WT --> MULT
    BOOT --> MULT
```

### الدلالة الإحصائية مقابل الأهمية العملية

| الحالة | التفسير السليم | القرار |
| :--- | :--- | :--- |
| `p = 0.001` لكن الأثر `+0.04%` (`CI = [0.02%, 0.06%]`) | دال إحصائياً بسبب ضخامة العينة، لكنه تافه تجارياً | **عدم الإطلاق** إذا كانت تكلفة الصيانة تفوق العائد |
| `p = 0.03` وأثر `+2.4%` (`CI = [0.3%, 4.5%]`) | دال إحصائياً ومهم عملياً | **مراجعة المؤشرات الوقائية** قبل التعميم |
| `p = 0.18` (`CI = [-0.5%, +2.8%]`) | عدم توفر دليل كافٍ (`No Stat-Sig`) | تمديد جمع البيانات (إن لزم) أو رفض الفرضية |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تفسير `p = 0.04` على أنه «احتمال 96% أن الفرضية صحيحة» | فهم خاطئ لمفهوم `p-value` يقود لثقة مفرطة | تعريف `p-value` كاحتمال رؤية بيانات بهذا التطرف لو كانت الفرضية الصفرية صحيحة |
| اختبار `10` شرائح بمستوى دلالة `alpha = 0.05` لكل شريحة دون تصحيح | احتمال ظهور شريحة واحدة «ناجحة» بالصدفة البحتة يرتفع إلى `~40%`! | تطبيق `Holm-Bonferroni` على `p-values` الخاصة بالشرائح |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Python for Data Analytics (95 videos)](https://www.deeplearning.ai/courses/python-for-data-analytics) — تطبيقات بايثون العملية في تنظيف البيانات وتحليلها وبناء المؤشرات.
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Seeing Theory — Frequentist Inference](https://seeing-theory.brown.edu/frequentist-inference/index.html) — تصور تفاعلي رائع لفترات الثقة واختبارات الفرضيات من جامعة براون.
- [NIST Engineering Statistics Handbook — Hypothesis Testing](https://www.itl.nist.gov/div898/handbook/prc/section3/prc3.htm) — دليل مرجعي دقيق لاختبارات المقارنة بين العينات وWelch t-test.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Linear Models for t-tests and ANOVA](https://www.youtube.com/watch?v=NF5_btOaCig) *(EN)* — *تطبيق اختبارات المقارنة بين المجموعات وتفسير النتائج.*
- [StatQuest — Bootstrapping Main Ideas](https://www.youtube.com/watch?v=isEcgoCmlO0) *(EN)* — *فهم تقنية Bootstrap وبناء فترات الثقة الموثوقة.*
- [StatQuest — Using Bootstrapping to Calculate p-values](https://www.youtube.com/watch?v=N4ZQQqyIf6k) *(EN)* — *حساب القيمة الاحتمالية p-value عبر إعادة المعاينة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ السكربت اختبارات الاستدلال الكاملة بمكتبة Python القياسية: `Two-Proportion Z-Test`، `Welch t-Test` مع تكامل سيمبسون لدالة t، `Bootstrap 95% CI` للوسيط، وتصحيح `Holm-Bonferroni`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/inference_and_bootstrap.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب الأهمية العملية (`Practical Significance`) ومقارنة Student مقابل Welch (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] إرفاق فترة الثقة `95% CI` وحجم الأثر مع كل `p-value`.
- [ ] تطبيق تصحيح `Holm-Bonferroni` عند تقسيم نتائج التجربة إلى شرائح متعددة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/inference_and_bootstrap.py`](examples/inference_and_bootstrap.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-experiment-design-and-ab-testing/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-data-storytelling/README.md)
