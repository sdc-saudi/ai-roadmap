[⬅️ المحطة السابقة](../06-dashboard-design-and-bi/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-statistical-inference-application/README.md)

---

# المحطة 07 — `Experiment design and A/B testing` | تصميم التجارب واختبارات A/B

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/07-experiment-design-and-ab-testing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — تصميم لوحات المؤشرات وذكاء الأعمال](../06-dashboard-design-and-bi/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ab_power_and_srm.py`](examples/ab_power_and_srm.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

اختبار `A/B` الفاشل يبدأ غالباً **قبل إطلاق التجربة لا بعده**: إما بتشغيل الاختبار بعدد زوار أصغر من اللازم (`Underpowered`)، أو إيقافه مبكراً بمجرد أن يصبح `p < 0.05` (**مشكلة التلصص `Peeking`**)، أو تجاهل خلل توزيع الزيارات (**`Sample Ratio Mismatch — SRM`**).  
تصميم التجربة السليم يثبّت الفرضية، المقياس الأساسي (`OEC`)، والمؤشر الوقائي، وحجم العينة المطلوب (`Power Analysis`) قبل كتابة سطر كود واحد.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب **حجم العينة المطلوب (`Sample Size`)** بناءً على المعدل الأساسي وأقل أثر قابل للاكتشاف (`MDE`) والقوة الإحصائية (`80%`).
2. تقدير مدة التجربة مع اشتراط دورة أسبوعية كاملة على الأقل (`>= 7 أيام`) لتفادي تحيز أيام الأسبوع.
3. تنفيذ فحص **تطابق نسبة العينة (`SRM Chi-Square Check`)** لاكتشاف أخطاء التوجيه أو البوتات قبل قراءة النتائج.
4. فهم مخاطر التلصص (`Peeking`) وتعدد الفرضيات (`Multiple Testing`) وإلزامية تثبيت المدة مسبقاً.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة تصميم تجربة A/B الموثوقة

```mermaid
flowchart LR
    H["1. تثبيت الفرضية + OEC + Guardrail"] --> PWR["2. حساب Sample Size وMDE"]
    PWR --> RUN["3. تشغيل المدة المقررة (>= 7 أيام)"]
    RUN --> SRM{"4. فحص SRM<br/>(p < 0.001)؟"}
    SRM -- "نعم (خلل توزيع)" --> FIX["إيقاف وإصلاح التوجيه (لا تفسّر النتائج)"]
    SRM -- "لا (توزيع سليم)" --> EVAL["5. الانتقال للاستدلال الإحصائي واتخاذ القرار"]
```

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الإحصائي | الحل الصحيح |
| :--- | :--- | :--- |
| إيقاف التجربة فور ظهور `p < 0.05` في اليوم الثاني (`Peeking`) | يرفع احتمال النتائج الإيجابية الكاذبة (`False Positives`) من `5%` إلى `> 25%` | الالتزام بالوصول إلى `N` المحسوب مسبقاً قبل التقييم النهائي |
| تحليل تجربة `50/50` سجلت `48,100` مقابل `51,900` زائر | تحيز اختياري في الخلفية يبطل كل الاستنتاجات | تشغيل اختبار `SRM` أولاً (`p < 0.001` يعني توقفاً فورياً للتحقيق) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Evan Miller — Sample Size Calculator for A/B Testing](https://www.evanmiller.org/ab-testing/sample-size.html) — المرجع التفاعلي القياسي لحساب حجم العينة وفهم علاقة MDE بالقوة الإحصائية.
- [Trustworthy Online Controlled Experiments (Kohavi et al.)](https://experimentguide.com/) — مرجع عملي شامل لأدوات الثقة في التجارب الرقمية وفحص SRM والمؤشرات الوقائية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Python Data Science: EDA, A/B Testing & BI](https://www.youtube.com/watch?v=FTpmwX94_Yo) *(EN)* — *تصميم اختبارات A/B وحساب أحجام العينات وتحليل النتائج.*
- [StatsCast — What is a Chi-Square Test?](https://www.youtube.com/watch?v=ZjdBM7NO7bY) *(EN)* — *استخدام اختبار كاي تربيع لفحص توازن عينات الاختبار (SRM).*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ السكربت حاسبة حجم العينة (باستخدام `Acklam` التقريبية لدالة التوزيع المعكوس `norm_ppf` بمكتبة Python القياسية فقط)، ثم يقدر عدد الأيام اللازمة ويفحص حالتين (توزيع سليم مقابل خلل `SRM`) باختبار كاي مربع.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ab_power_and_srm.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — بناء جدول حساسية MDE وتقدير مدة التجربة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب حجم العينة لكل مجموعة انطلاقاً من `baseline` و`MDE` و`alpha` و`power`.
- [ ] تشغيل فحص `SRM` كبوابة إلزامية تسبق قراءة أي نتيجة تحويل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ab_power_and_srm.py`](examples/ab_power_and_srm.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-dashboard-design-and-bi/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-statistical-inference-application/README.md)
