[⬅️ المحطة السابقة](../11-time-series-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-causal-reasoning-for-analytics/README.md)

---

# المحطة 12 — `Segmentation and cohort analysis` | التجزئة وتحليل المجموعات (Cohort Analysis)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/12-segmentation-and-cohort-analysis/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — تحليل السلاسل الزمنية](../11-time-series-analysis/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rfm_and_cohort_retention.py`](examples/rfm_and_cohort_retention.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المتوسطات الإجمالية للعملاء تخفي واقعين متناقضين: قد يرتفع إجمالي المستخدمين الجدد بينما تتسرب الدفعات القديمة بصمت (**دلو مثقوب — `Leaky Bucket`**)!  
يكشف **تحليل المجموعات (`Cohort Analysis`)** مسار الاحتفاظ الزمني (`M0 → M1 → M2...`) لكل دفعة اشتراك، بينما يقسّم نموذج **`RFM` (الحداثة، التكرار، القيمة النقدية)** العملاء إلى شرائح واضحة لتوجيه حملات الاستبقاء بأعلى عائد.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء **مصفوفة الاحتفاظ الشهرية للمجموعات (`Cohort Retention Matrix`)** من أحداث العمليات المؤرخة.
2. تشخيص أثر تحسين الإعداد الأولي بمقارنة احتفاظ المجموعات الحديثة (`2025-04`) مع الأقدم (`2025-01`).
3. تطبيق تقييم **`RFM` الخماسي (`1–5 Quintiles`)** وتصنيف العملاء إلى `Champions` و`Loyal` و`At Risk` و`New Promising` و`Hibernating`.
4. ربط كل شريحة `RFM` بإجراء عملي واضح وحساب القيمة الإجمالية (`LTV`) لكل شريحة.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار بناء مصفوفة المجموعات وتجزئة RFM

```mermaid
flowchart LR
    EVT["Customer Transactions<br/>(customer_id, tx_date, amount)"] --> COH["Cohort Assignment<br/>(First Signup Month -> M0..Mk)"]
    EVT --> RFM["RFM Features<br/>(Recency, Frequency, Monetary)"]
    COH --> MAT["Retention Matrix (%)<br/>كشف تحسن أو تدهور الدفعات"]
    RFM --> SEG["5-Segment Taxonomy<br/>Champions / Loyal / At Risk / ..."]
```

### دليل شرائح RFM وقرارات الأعمال

| الشريحة | الوصف السلوكي | الإجراء التسويقي / التشغيلي |
| :--- | :--- | :--- |
| **`Champions`** | اشتروا حديثاً، بتكرار عالٍ، وبأكبر مبالغ (`R>=4, F>=4, M>=4`) | برامج ولاء ومراجعات مبكرة للميزات الجديدة دون خصومات حرق هوامش |
| **`At Risk`** | أنفقوا مبالغ عالية سابقاً لكنهم غابوا مؤخراً (`R<=2, M>=3`) | حملة استرجاع مخصصة من فريق نجاح العملاء قبل فقدانهم نهائياً |
| **`New Promising`** | عملاء جدد اشتروا حديثاً مرة أو مرتين (`R>=4, F<=2`) | إرشاد استخدام ذكي لدفعهم نحو الشراء المتكرر |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| الاكتفاء بمتابعة نسبة الاحتفاظ الإجمالية للشركة دون تفكيك حسب تاريخ التسجيل | تخفي طفرات التسجيل الجديد تراجع الاحتفاظ الحقيقي | قراءة مصفوفة المجموعات (`Cohort`) سطراً بسطر وعموداً بعمود |
| منح خصم موحّد لكل العملاء عبر البريد | إهدار الهامش على عملاء شريحة `Champions` الذين سيشترون بلا خصم | استهداف شريحة `At Risk` فقط بحوافز مدروسة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Amplitude — Mastering Cohort Analysis](https://amplitude.com/blog/cohort-analysis) — دليل تطبيقي متعمق لبناء مصفوفات الاحتفاظ وقراءة منحنيات استقرار المستخدمين.
- [Google Analytics — Cohort Analysis Concepts](https://support.google.com/analytics/answer/9079297) — مرجع عملي لتعريف المجموعات الزمنية (`Acquisition Date`) وحساب نسب الاحتفاظ.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — K-means Clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) *(EN)* — *تقسيم العملاء إلى شرائح متجانسة باستخدام K-means.*
- [Alex The Analyst — Ultimate Data Analyst Bootcamp](https://www.youtube.com/watch?v=wQQR60KtnFY) *(EN)* — *تحليل الأفواج والاحتفاظ بالعملاء داخل بيانات التجارة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يولّد السكربت `240` عميلاً موزعين عبر 5 دفعات تسجيل شهرية، ويبني مصفوفة الاحتفاظ `M0..M5`، ثم يصنف جميع العملاء في شرائح `RFM` مع حساب عدد العملاء وإجمالي القيمة الدائمة (`LTV`) لكل شريحة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/rfm_and_cohort_retention.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب مصفوفة إيراد المجموعات (`Cohort Revenue`) ومتوسط LTV للشريحة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] بناء مصفوفة `Cohort Retention` والتأكد من أن `M0 = 100.0%` دائماً.
- [ ] حساب درجات `RFM` الخماسية وربط الشرائح بقرارات استبقاء مختلفة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rfm_and_cohort_retention.py`](examples/rfm_and_cohort_retention.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-time-series-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-causal-reasoning-for-analytics/README.md)
