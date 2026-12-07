[⬅️ المحطة السابقة](../09-imbalanced-data-and-calibration/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-benchmark-3-models-tuning/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-time-series-and-forecasting/README.md)

---

# المحطة 10 — `Explainability and error analysis` | قابلية التفسير وتحليل الأخطاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/10-explainability-and-error-analysis/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/explainability_error_analysis.py`](examples/explainability_error_analysis.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

معرفة الدقة الكلية للنموذج لا تكشف *لماذا* يتخذ قراراته ولا *أين* يفشل في الواقع؛ فقد يحقق النموذج `88%` إجمالاً لكنه يرتكب `40%` من الأخطاء على شريحة واحدة مثل الحسابات الناشئة!

توفّر هذه المحطة أداتين جوهريتين للممارس: **أهمية الخصائص بالتبديل (`Permutation Importance`)** والتفسير المحلي لكل حالة، مع **تحليل الأخطاء حسب الشرائح (`Slice-Based Error Analysis`)** لتوجيه التحسينات بدقة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب **أهمية الخصائص بالتبديل (`Permutation Importance`)** على مجموعة التحقق لا على التدريب.
2. توليد تفسير محلي (`Leave-One-Out Attribution`) يوضح مساهمة كل ميزة في توقع حالة بعينها.
3. تفكيك الأخطاء (`FN Rate / Accuracy`) حسب الشرائح لاكتشاف الشرائح الضعيفة الخفية.
4. التمييز بين الخاصية المؤثرة حقاً وخاصية الضوضاء (`Noise Feature`).

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة الفهم والتحسين الموجه بالخطأ

```mermaid
flowchart LR
    VAL["مجموعة التحقق المحجوزة"] --> PI["Permutation Importance (تحديد المحركات الحقيقية)"]
    VAL --> SL["Slice Error Analysis (حساب FN Rate لكل شريحة)"]
    SL --> WEAK["اكتشاف الشريحة الأضعف (new_startup)"]
    WEAK --> FIX["هندسة ميزة تفاعلية أو جمع بيانات إضافية للشريحة"]
```

### التفسير الشمولي مقابل المحلي وتحليل الشرائح

| الأداة | المستوى | السؤال الذي تجيب عنه |
| :--- | :--- | :--- |
| `Permutation Importance` | شمولي (`Global`) | كم تهبط جودة النموذج على التحقق إذا أفسدنا ترتيب هذا العمود؟ |
| `Local Attribution` | فردي (`Local`) | لماذا حصل هذا العميل تحديداً على درجة خطورة مرتفعة؟ |
| `Slice Error Analysis` | شرائحي (`Subgroup`) | في أي مدينة أو فئة عملاء تتركز الأخطاء الكارثية (`FN/FP`)؟ |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حساب `Permutation Importance` على مجموعة التدريب | تبدو خصائص الضوضاء مهمة لأن النموذج حفظ ضوضاء التدريب! | التشغيل دائماً على مجموعة التحقق/الاختبار مع تكرارات متعددة (`n_repeats`) |
| الاكتفاء بالمتوسط العام دون تفكيك الأخطاء عبر الشرائح | يختفي تدهور حاد في شريحة صغيرة وسط دقة جيدة للشرائح الكبيرة | مراقبة `fn_rate` و`accuracy` لكل شريحة حرجة قبل أي إطلاق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Christoph Molnar — Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) — الكتاب المرجعي المفتوح لتفسير النماذج وأهمية التبديل وSHAP.
- [scikit-learn — Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) — التفاصيل المنهجية لأهمية التبديل وتحذيرات الخصائص المرتبطة.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Bias and Variance Tradeoff](https://www.youtube.com/watch?v=EuBBz3bI-aA) *(EN)* — *تشخيص أخطاء النموذج بين ضعف التعلّم والتخصيص الزائد.*
- [StatQuest — XGBoost in Python from Start to Finish](https://www.youtube.com/watch?v=GrJP9FLV3FE) *(EN)* — *قراءة أهمية الخصائص وتحليل سلوك النموذج في التنبؤات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب السكربت أهمية التبديل عبر `8` تكرارات والتفسير المحلي لحالة مفردة، ثم يكشف شريحة `new_startup` ذات معدل الأخطاء السالبة الكاذبة (`FN Rate`) المرتفع.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/explainability_error_analysis.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — معالجة ضعف شريحة new_startup بإضافة ميزة تفاعلية والتحقق من التحسن (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تشغيل `Permutation Importance` على التحقق وتفسير شريط الانحراف المعياري.
- [ ] فحص معدل `FN Rate` عبر شرائح الأعمال قبل الاعتماد.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/explainability_error_analysis.py`](examples/explainability_error_analysis.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المتوسط**](../project-benchmark-3-models-tuning/README.md).

---

[⬅️ المحطة السابقة](../09-imbalanced-data-and-calibration/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-benchmark-3-models-tuning/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-time-series-and-forecasting/README.md)
