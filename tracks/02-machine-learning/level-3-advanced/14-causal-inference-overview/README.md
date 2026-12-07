[⬅️ المحطة السابقة](../13-anomaly-detection/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-robustness-and-fairness/README.md)

---

# المحطة 14 — `Causal inference overview` | مدخل إلى الاستدلال السببي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/14-causal-inference-overview/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — كشف الشذوذ](../13-anomaly-detection/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/causal_did_psm.py`](examples/causal_did_psm.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

التنبؤ بالارتباط لا يكفي لاتخاذ القرار! فقد تلاحظ البيانات أن العملاء الحاصلين على قسيمة ولاء ينفقون أكثر بمقدار `12` ريالاً، بينما الأثر السببي الحقيقي للقسيمة لا يتجاوز `4` ريالات؛ لأن العملاء ذوي التفاعل العالي أصلاً هم من فعّلوا القسيمة (**`Selection Bias & Confounding`**).

تقدم هذه المحطة مبادئ الاستدلال السببي في غياب التجارب العشوائية: تعريف **`ATE` و`ATT`**، وضبط التحيز عبر **درجة الميل المرجّحة (`Propensity Score IPW`)** و**الفرق في الفروقات (`Difference-in-Differences`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز العملي بين الارتباط الرصدي الخام والأثر السببي الحقيقي (`ATE / ATT`).
2. تشخيص أثر المتغير المربك (`Confounder`) وتحيز الاختيار الذاتي على التقدير الساذج.
3. تقدير الأثر السببي باستخدام الترجيح بعكس الاحتمال (**`Propensity Score IPW`**).
4. تطبيق مقدّر الفرق في الفروقات (**`Difference-in-Differences — DiD`**) لعزل الاتجاه الزمني المشترك.

---

## 3. الشرح المفاهيمي والتقني المركز

### رسم بياني سببي (`DAG`) وتحيز المتغير المربك

```mermaid
flowchart TD
    CONF["المتغير المربك (تفاعل العميل المسبق)"] --> T["تفعيل الميزة (Treatment T)"]
    CONF --> Y["الإنفاق المستقبلي (Outcome Y)"]
    T -- "الأثر السببي الحقيقي (+4.0)" --> Y
```

### مقارنة أدوات الاستدلال السببي الرصدي

| المنهج | الفكرة الأساسية | الفرضية الحرجة |
| :--- | :--- | :--- |
| **الفرق الساذج** | `E[Y \| T=1] - E[Y \| T=0]` | يتجاهل التحيز تماماً ويفشل عند وجود مربكات |
| **`Propensity IPW`** | ترجيح كل عينة بعكس احتمال تلقيها المعالجة `e(X)` | عدم وجود مربكات خفية غير مقاسة (`Unconfoundedness`) |
| **`Diff-in-Diff`** | `(T_post - T_pre) - (C_post - C_pre)` | فرضية الاتجاهات المتوازية (`Parallel Trends`) قبل التدخل |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترجيح `IPW` بدون قص درجات الميل القريبة من `0` أو `1` | تنفجر الأوزان (`1 / 0.001 = 1000`) ويهيمن مستخدم واحد على التقدير كله | تقييد درجات الميل (مثل `[0.05, 0.95]`) واستخدام صيغة `Hajek` المستقرة |
| إدخال متغير حدث *بعد* المعالجة ضمن معادلة درجة الميل | يحجب الأثر الحقيقي أو يولّد تحيز التصادم (`Collider Bias`) | إدراج الخصائص السابقة لحظة القرار فقط (`Pre-Treatment Covariates`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Matheus Facure — Causal Inference for The Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) — كتاب عملي ممتاز ببايثون حول درجات الميل وIPW وDiff-in-Diff.
- [Brady Neal — Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course) — مساق منهجي شامل في الرسوم السببية والنتائج المحتملة.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — p-values: Meaning & Interpretation](https://www.youtube.com/watch?v=vemZtEM63GY) *(EN)* — *التمييز الإحصائي الدقيق في تفسير النتائج والفروق.*
- [freeCodeCamp.org — Statistics Full University Course](https://www.youtube.com/watch?v=xxpc-HPKN28) *(EN)* — *أسس التصميم التجريبي والاستدلال الإحصائي الصحيح.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي السكربت تجربة مربكة بأثر سببي حقيقي `+4.0`، ويُظهر تضخم الفرق الساذج مقارنة باستعادة القيمة الدقيقة عبر `IPW` و`DiD`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/causal_did_psm.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار تحقق الاتجاه الموازي (Placebo DiD) وتوازن الأوزان (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] توضيح الفرق بين نموذج تنبؤي جيد وتقدير سببي صحيح.
- [ ] تنفيذ `IPW` مع قص الاحتمالات وتطبيق `DiD` على بيانات ما قبل وما بعد.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/causal_did_psm.py`](examples/causal_did_psm.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-anomaly-detection/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-robustness-and-fairness/README.md)
