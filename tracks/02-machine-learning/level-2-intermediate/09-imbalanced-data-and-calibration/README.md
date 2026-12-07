[⬅️ المحطة السابقة](../08-unsupervised-learning/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-explainability-and-error-analysis/README.md)

---

# المحطة 09 — `Imbalanced data and calibration` | البيانات غير المتوازنة ومعايرة الاحتمالات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/09-imbalanced-data-and-calibration/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — التعلّم غير الخاضع للإشراف](../08-unsupervised-learning/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/imbalanced_calibration.py`](examples/imbalanced_calibration.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في كشف الاحتيال أو الأعطال الصناعية أو الموافقة الائتمانية لا تتجاوز الفئة الإيجابية غالباً `2% – 10%`، كما أن متخذ القرار لا يريد فقط تصنيفاً ثنائياً `0/1` بل يريد **احتمالاً صادقاً (`Calibrated Probability`)**.

توضح هذه المحطة كيف تشوّه أوزان الفئات (`pos_weight`) أو إعادة أخذ العينات الاحتمالات الخام، وكيف نستعيد الصدق الإحصائي عبر **معايرة بلات (`Platt Calibration`)** وقياسها بمؤشري **`Brier Score`** و**`ECE`**، مع ضبط عتبة القرار وفق مصفوفة التكلفة (`Cost-Sensitive Thresholding`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق ترجيح الفئة الأقلية (`pos_weight`) لرفع حساسية النموذج على البيانات المختلة.
2. ملاحظة انحراف الاحتمالات بعد الترجيح ومعايرتها بطريقة **`Platt Calibration`** على شريحة معايرة منفصلة.
3. قياس جودة المعايرة رقمياً بمؤشري **`Brier Score`** و**`Expected Calibration Error (ECE)`**.
4. اختيار عتبة القرار المثلى بناءً على تكلفة `FP` مقابل تكلفة `FN` لا عند العتبة الافتراضية `0.5`.

---

## 3. الشرح المفاهيمي والتقني المركز

### فصل التدريب عن المعايرة وضبط العتبة

```mermaid
flowchart LR
    SPLIT["Train / Calibration / Test"] --> TR["Train (pos_weight=8.0)"]
    TR --> RAW["احتمالات مرتّبة لكنها متضخمة"]
    RAW --> CAL["Platt Calibration على Calibration Fold"]
    CAL --> PROB["احتمالات معايرة (Brier & ECE منخفضان)"]
    PROB --> THR["ضبط عتبة التكلفة (FN Cost vs FP Cost)"]
```

### مؤشرات المعايرة والقرار الاقتصادي

| المفهوم | المعنى العملي | القاعدة الذهبية |
| :--- | :--- | :--- |
| **`Brier Score`** | متوسط مربع الفرق بين الاحتمال والنتيجة `(p - y)²` | الأصغر أفضل؛ يجمع بين دقة الترتيب والمعايرة |
| **`ECE`** | الفرق المرجّح بين الثقة المتوقعة والدقة الفعلية عبر الشرائح | يفضّل `ECE < 0.03` للأنظمة المعتمدة على الاحتمال |
| **عتبة التكلفة** | العتبة التي تصغّر `FP * cost_fp + FN * cost_fn` | لا تثبت على `0.50` إذا كانت تكلفة تفويت الحالة أضعاف الإنذار الكاذب |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل `SMOTE` أو المعايرة قبل تقسيم `Train / Test` | تنتقل عينات مصنّعة متقاربة للاختبار وتضخّم التقييم | التوازن والمعايرة داخل بيانات التدريب/المعايرة فقط، والاختبار يبقى ببيئته الأصلية المختلة |
| استخدام احتمالات نموذج مرجّح (`pos_weight=10`) مباشرة لحساب المخاطر المالية | يتوقع النموذج احتمالاً `70%` بينما المعدل الحقيقي لا يتجاوز `20%` | تطبيق معايرة `Platt` أو `Isotonic` على شريحة معايرة محجوزة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html) — شرح معايرة بلات والمعايرة الأيزوتونية ومخططات الموثوقية.
- [Google ML Crash Course — Imbalanced Datasets](https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets) — استراتيجيات تقليل التحيز نحو الفئة الغالبة وضبط الأوزان.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — ROC and AUC, Clearly Explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(EN)* — *اختيار عتبة القرار ومقاييس ROC للتعامل مع عدم توازن الفئات.*
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — *التركيز على Precision وRecall عند ندرة الفئة الإيجابية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدرّب السكربت مصنّفاً مرجّحاً (`pos_weight=8.0`) على بيانات بنسبة إيجابية `~10%`، ثم يطبّق `Platt Calibration` لخفض `Brier` و`ECE` بشكل ملموس ويختار العتبة المثلى لتكلفة `FN=8, FP=1`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/imbalanced_calibration.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — بناء جدول مخطط الموثوقية (Reliability Bins) واختبار عتبات تكلفة جديدة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب الحاجة لمعايرة الاحتمالات بعد تعديل أوزان الفئات.
- [ ] حساب `Brier Score` و`ECE` واختيار العتبة الاقتصادية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/imbalanced_calibration.py`](examples/imbalanced_calibration.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-unsupervised-learning/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-explainability-and-error-analysis/README.md)
