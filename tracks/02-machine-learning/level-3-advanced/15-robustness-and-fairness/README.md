[⬅️ المحطة السابقة](../14-causal-inference-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-forecasting-or-recommendation-benchmark/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-experiment-tracking-and-reproducibility/README.md)

---

# المحطة 15 — `Robustness and fairness` | المتانة والعدالة في النماذج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/15-robustness-and-fairness/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — مدخل إلى الاستدلال السببي](../14-causal-inference-overview/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/robustness_and_fairness.py`](examples/robustness_and_fairness.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

حذف عمود `الجنس` أو `المنطقة` من البيانات لا يضمن أبداً عدالة النموذج؛ لأن الخصائص البديلة (`Proxy Features`) تحمل التحيز ذاته بصمت! وبالمثل، قد يتغير قرار النموذج فجأة عند تغير طفيف في دخل العميل (`Fragility`).

تركّز هذه المحطة على القياس الكمي للعدالة (**`Demographic Parity`**، و**`Equal Opportunity`**، و**`Equalized Odds`**)، ومعالجتها بضبط العتبات، مع اختبار متانة النموذج تحت الضوضاء (`Perturbation Flip Rate`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب مؤشرات العدالة الخوارزمية: فجوة التكافؤ الديموغرافي وتكافؤ الفرص (`TPR Gap`) وتساوي الاحتمالات (`Equalized Odds`).
2. فهم كيف تسرّب الخصائص البديلة (`Proxy Features`) التمييز حتى عند إخفاء السمة الحساسة.
3. تطبيق معالجة ما بعد التدريب (`Equal Opportunity Thresholding`) وملاحظة المفاضلة مع الدقة الكلية.
4. قياس متانة النموذج تحت الاضطرابات الطفيفة عبر **`Perturbation Flip Rate`**.

---

## 3. الشرح المفاهيمي والتقني المركز

### تدقيق العدالة والمتانة قبل اعتماد النموذج

```mermaid
flowchart LR
    MOD["توقعات النموذج الخام"] --> FAIR["قياس فجوات الشرائح (DP / TPR / FPR)"]
    MOD --> ROB["اختبار الضوضاء (Perturbation Flip Rate)"]
    FAIR -- "TPR Gap > 0.05" --> MIT["معايرة عتبات الشرائح (Equal Opportunity)"]
    MIT --> REEVAL["إعادة التحقق من العدالة والدقة"]
```

### الفروق الجوهرية بين مقاييس العدالة

| المقياس | ماذا يساوي بين المجموعات؟ | متى يناسب استخدامه؟ |
| :--- | :--- | :--- |
| **`Demographic Parity`** | نسبة القبول الكلية (`pos_rate`) | عندما لا يفترض وجود فرق حقيقي بين المجموعات في الأساس |
| **`Equal Opportunity`** | معدل الالتقاط الصحيح (`TPR`) للمؤهلين فعلاً | التوظيف والمنح والائتمان حيث يجب منح المؤهل فرصة متساوية |
| **`Equalized Odds`** | تساوي كلٍّ من `TPR` و`FPR` معاً | القرارات الحساسة التي يضر فيها الخطأ الإيجابي والسلبي معاً |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حذف السمة الحساسة والاكتفاء بذلك ('Fairness through Unawareness') | تستعوض الخوارزمية السمة الحساسة فوراً بخصائص بديلة كالحي أو نوع الجهاز | قياس فجوات `TPR/FPR` صراحةً عبر المجموعات أثناء التحقق |
| إهمال اختبار حساسية القرار للضوضاء الصغيرة | ينقلب القرار لدى عملاء الحدود مع تغيّر طفيف غير مبرر في البيانات | قياس `perturbation_flip_rate` ومراجعة التدرجات الحادة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Fairlearn Documentation — Fairness Metrics & Mitigations](https://fairlearn.org/main/user_guide/index.html) — المرجع العملي لمؤشرات العدالة وخوارزميات التخفيف ومفاضلاتها.
- [Google Responsible AI Practices — Fairness](https://ai.google/responsibility/responsible-ai-practices/) — الممارسات الميدانية لتقييم تحيز المجموعات وفحص الشرائح.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *فحص عدالة النماذج ومتانة التنبؤات عبر الشرائح المختلفة.*
- [StatQuest — Regularization: Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30) *(EN)* — *تخفيف حساسية النماذج للضوضاء عبر التنظيم الرياضي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقيس السكربت تحيز نموذج يعتمد على خاصية بديلة (`proxy`) تضر بمجموعة `Group_B`، ثم يخفض فجوة `Equal Opportunity TPR` من أكثر من `15%` إلى أقل من `6%` مع فحص `Flip Rate` تحت الضوضاء.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/robustness_and_fairness.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار حساسية المتانة ومقارنة الدقة قبل وبعد ضبط العدالة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التفريق بين `Demographic Parity` و`Equal Opportunity` و`Equalized Odds`.
- [ ] فهم سبب ضرورة قياس التحيز حتى بعد حذف العمود الحساس.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/robustness_and_fairness.py`](examples/robustness_and_fairness.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المتقدم**](../project-forecasting-or-recommendation-benchmark/README.md).

---

[⬅️ المحطة السابقة](../14-causal-inference-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-forecasting-or-recommendation-benchmark/README.md) · [المحطة التالية ➡️](../../level-4-professional/16-experiment-tracking-and-reproducibility/README.md)
