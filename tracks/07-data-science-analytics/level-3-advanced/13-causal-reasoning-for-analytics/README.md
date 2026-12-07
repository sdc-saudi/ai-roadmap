[⬅️ المحطة السابقة](../12-segmentation-and-cohort-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-advanced-sql-and-data-modeling/README.md)

---

# المحطة 13 — `Causal reasoning for analytics` | التفكير السببي في التحليلات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/13-causal-reasoning-for-analytics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — التجزئة وتحليل المجموعات](../12-segmentation-and-cohort-analysis/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/did_and_confounding_lab.py`](examples/did_and_confounding_lab.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يتعذر إجراء تجربة `A/B` عشوائية—مثل إطلاق مستودع شحن سريع في مدينة دون أخرى أو تحليل حملة بريدية اختيارية—تقع التحليلات الساذجة في فخ **العوامل المربكة (`Confounding Variables`)**.  
يوفّر **التفكير السببي (`Causal Reasoning`)** أدوات عملية لفصل الأثر السببي الحقيقي عن الارتباط الزائف: رسم الرسوم البيانية السببية (**`DAGs`**)، التعديل الطبقي (**`Backdoor Adjustment`**)، وأسلوب **الفرق في الفروق (`Difference-in-Differences — DiD`)** مع فحص الاتجاهات المتوازية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. رسم **الرسوم الموجهة غير الدورية (`Causal DAGs`)** لتمييز العوامل المربكة (`Confounders`) والوسطاء (`Mediators`) والمصادمات (`Colliders`).
2. قياس كيف يضخم التحيز الإرباكي الفارق الساذج (`+90 SAR` بدلاً من `+12 SAR`) وتصحيحه عبر **التعديل الطبقي (`Stratification`)**.
3. تقدير الأثر السببي في التجارب شبه الطبيعية عبر **الفرق في الفروق (`DiD`)**.
4. التحقق من افتراض **الاتجاهات المتوازية (`Parallel Trends`)** باستخدام اختبار وهمي في فترة ما قبل الإطلاق (`Placebo Check`).

---

## 3. الشرح المفاهيمي والتقني المركز

### الرسم السببي (DAG) لتصحيح التحيز الإرباكي وتقدير DiD

```mermaid
flowchart LR
    VIP["Confounder: VIP Tenure<br/>(عميل مميز)"] --> EMAIL["Treatment: Opened Campaign Email"]
    VIP --> SPEND["Outcome: Monthly Spend (SAR)"]
    EMAIL -- "True Effect (+12 SAR)" --> SPEND
```

### متى نستخدم التعديل الطبقي مقابل الفرق في الفروق؟

| المنهج | الفكرة الأساسية | الشرط الحرج للصحة |
| :--- | :--- | :--- |
| **التعديل الطبقي (`Backdoor Adjustment`)** | حساب الأثر داخل كل طبقة متجانسة (`VIP` و`Non-VIP`) ثم أخذ المتوسط المرجح | عدم وجود عوامل مربكة غير مقاسة (`No Unmeasured Confounding`) |
| **الفرق في الفروق (`DiD`)** | طرح تغير المجموعة الضابطة من تغير المجموعة المعالجة (`(Post-Pre)_T - (Post-Pre)_C`) | توازن اتجاه المجموعتين قبل التدخل (**`Parallel Trends`**) |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| قياس أثر برنامج الولاء بمقارنة من اشتركوا طوعياً مع من لم يشتركوا | يبدو الأثر ضخماً لأن الأكثر إنفاقاً هم أصلاً من اشتركوا (`Selection Bias`) | التحكم في الإنفاق التاريخي عبر التعديل الطبقي أو مطابقة العينات أو `DiD` |
| تطبيق `DiD` بين مدينتين إحداهما تنمو أسرع قبل الإطلاق | يلتقط `DiD` فرق النمو السابق على أنه أثر الميزة الجديدة | التحقق من الاتجاهات قبل الإطلاق بإجراء `Placebo DiD` على أشهر ما قبل الإطلاق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Causal Inference for The Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) — كتاب عملي مفتوح يشرح الرسوم السببية (`DAGs`) والتحيز الإرباكي و`DiD` بأمثلة بايثون واضحة.
- [The Effect — An Introduction to Research Design and Causality](https://theeffectbook.net/) — مرجع ممتاز لفهم المتغيرات المربكة والنماذج السببية والفرق في الفروق.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Statistics Full University Course](https://www.youtube.com/watch?v=xxpc-HPKN28) *(EN)* — *التمييز بين الارتباط والسببية في الدراسات التحليلية.*
- [StatQuest — How to Calculate p-values](https://www.youtube.com/watch?v=JQc3yx0-Q9E) *(EN)* — *التحقق الصارم من الدلالة الإحصائية في تقييم الأثر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي السكربت تجربتين سببيتين: الأولى تكشف تضخيم التحيز الإرباكي (`+90 SAR` ساذجاً مقابل `+12 SAR` بالتعديل الطبقي)، والثانية تطبّق `Difference-in-Differences` لإطلاق التوصيل السريع مع اختبار اتجاهات متوازية وهمي (`Placebo`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/did_and_confounding_lab.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فترات ثقة Bootstrap لتقدير `DiD` واختبار فشل الاتجاهات المتوازية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] رسم المخطط السببي (`DAG`) وتحديد المتغيرات المربكة قبل مقارنة أي مجموعتين غير عشوائيتين.
- [ ] التحقق من `Parallel Trends` باختبار `Placebo` قبل اعتماد نتيجة `DiD`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/did_and_confounding_lab.py`](examples/did_and_confounding_lab.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-segmentation-and-cohort-analysis/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-advanced-sql-and-data-modeling/README.md)
