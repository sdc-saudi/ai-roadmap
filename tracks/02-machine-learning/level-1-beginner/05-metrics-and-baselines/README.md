[⬅️ المحطة السابقة](../04-regression-and-classification/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-predictive-model-leakage-safe-split/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-tree-ensembles-and-boosting/README.md)

---

# المحطة 05 — `Metrics and baselines` | مقاييس التقييم وخطوط الأساس

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/05-metrics-and-baselines/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — الانحدار والتصنيف](../04-regression-and-classification/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/metrics_and_baselines.py`](examples/metrics_and_baselines.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تحقيق نموذج دقة `90%` لا يعني شيئاً إذا كانت `90%` من العينات أصلاً تنتمي للفئة السالبة! اختيار المقياس الخاطئ يخفي فشل النموذج في كشف الحالات الحرجة مثل الاحتيال أو الأعطال.

تعرض هذه المحطة منظومة التقييم الصحيحة: مصفوفة الالتباس، `Precision / Recall / F1`، منحنى `ROC-AUC` و`PR-AUC` للتصنيف، و`MAE / RMSE / MAPE / R²` للانحدار، مع مقارنة إلزامية أمام خطوط الأساس البسيطة (`Dummy Baselines`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء مصفوفة الالتباس (`TP, FP, TN, FN`) وحساب `Precision` و`Recall` و`F1` يدوياً.
2. حساب `ROC-AUC` و`PR-AUC` مباشرة من الاحتمالات المرتّبة وفهم متى يتفوق `PR-AUC` في البيانات المختلة.
3. التفريق بين `MAE` المقاوم للقيم الشاذة و`RMSE` المعاقِب للأخطاء الكبيرة و`R²` في مسائل الانحدار.
4. مقارنة أي نموذج متعلّم أمام `Majority Dummy` و`Mean Regressor` لإثبات القيمة المضافة.

---

## 3. الشرح المفاهيمي والتقني المركز

### اختيار المقياس الصحيح حسب المسألة

```mermaid
flowchart TD
    TASK["نوع المهمة"] --> CLF["التصنيف (Classification)"]
    TASK --> REG["الانحدار (Regression)"]
    CLF --> BAL{"هل الفئات متوازنة؟"}
    BAL -- "نعم" --> ROC["Accuracy + F1 + ROC-AUC"]
    BAL -- "لا (أقل من 15%)" --> PR["PR-AUC + Recall / Precision + Cost"]
    REG --> OUT{"هل القيم الشاذة حرجة؟"}
    OUT -- "نعم" --> RMSE["RMSE + R²"]
    OUT -- "لا" --> MAE["MAE + MAPE"]
```

### تفسير مصفوفة الالتباس والأخطاء

| المقياس | ماذا يقيس فعلياً؟ | متى يكون هو الأهم؟ |
| :--- | :--- | :--- |
| **`Precision`** | من بين كل من تنبأ النموذج بإيجابيته، كم منهم صحيح؟ | عندما تكون الإنذارات الكاذبة (`FP`) مكلفة أو مزعجة |
| **`Recall`** | من بين كل الحالات الإيجابية الحقيقية، كم استطاع النموذج التقاطه؟ | عندما يكون تفويت الحالة (`FN`) خطيراً كالاحتيال أو الأمراض |
| **`PR-AUC`** | التوازن عبر كل العتبات مع التركيز على الفئة النادرة | عند اختلال الفئات الحاد (`1% - 10%` إيجابي) |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاحتفاء بمقياس `Accuracy = 95%` على بيانات نسبة الإيجابي فيها `5%` | نموذج يتنبأ دائماً بالقيمة `0` يحصل على `95%` دقة مع `Recall = 0`! | اعتماد `F1` و`PR-AUC` والمقارنة المباشرة مع `Majority Dummy` |
| تجاهل `MAPE` عند وجود قيم حقيقية قريبة من الصفر | ينفجر الخطأ النسبي القسمةً على أرقام شبه صفرية | استخدام `MAE` أو `wMAPE` (مجموع الأخطاء على مجموع القيم) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Metrics and Scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) — المرجع الشامل لجميع مقاييس التصنيف والانحدار والترتيب.
- [Google ML Crash Course — Classification Metrics](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) — شرح بصري لمصفوفة الالتباس وعتبة التصنيف ومنحنى ROC.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — *قراءة مصفوفة الارتباك وحساب الدقة والاسترجاع.*
- [StatQuest — ROC and AUC, Clearly Explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(EN)* — *فهم منحنى ROC ومقياس AUC ومقارنة النماذج بخط الأساس.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب السكربت جميع مقاييس التصنيف (`Confusion Matrix, F1, ROC-AUC, PR-AUC`) ومقاييس الانحدار (`MAE, RMSE, MAPE, R²`)، ويثبت عددياً تفوق النموذج المدرب على خطوط الأساس الوهمية.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/metrics_and_baselines.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب wMAPE واستكشاف منحنى Precision-Recall عبر العتبات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التفريق الدقيق بين `ROC-AUC` و`PR-AUC` عند اختلال الفئات.
- [ ] مقارنة كل نموذج جديد بخط أساس واضح (`Dummy Baseline`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/metrics_and_baselines.py`](examples/metrics_and_baselines.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المبتدئ**](../project-predictive-model-leakage-safe-split/README.md).

---

[⬅️ المحطة السابقة](../04-regression-and-classification/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-predictive-model-leakage-safe-split/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-tree-ensembles-and-boosting/README.md)
