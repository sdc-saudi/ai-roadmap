[⬅️ المحطة السابقة](../12-recommender-systems/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-causal-inference-overview/README.md)

---

# المحطة 13 — `Anomaly detection` | كشف الشذوذ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/13-anomaly-detection/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — أنظمة التوصية](../12-recommender-systems/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/anomaly_detectors.py`](examples/anomaly_detectors.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في مراقبة الخوادم والمعاملات المالية والحساسات الصناعية، تظهر أنماط شاذة جديدة لم يسبق تصنيفها من قبل، كما تتخفى بعض حالات الشذوذ داخل النطاقات الطبيعية لكل متغير منفرداً (**`Contextual Anomalies`**)!

تشرح هذه المحطة الفارق بين الكشف الإحصائي المقاوم أحادي البعد (**`Modified Z-Score / MAD`**) وبين خوارزمية **غابة العزل (`Isolation Forest`)** التي تعزل النقاط الشاذة بمسارات شجرية قصيرة جداً.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب **`Modified Z-Score`** المعتمد على الوسيط و`MAD` المقاوم لتأثير القيم المتطرفة نفسها.
2. فهم فكرة **غابة العزل (`Isolation Forest`)** وحساب درجة الشذوذ من متوسط طول المسار `E(h(x))`.
3. كشف الشذوذ متعدد الأبعاد والسياقي حيث تفشل المقاييس أحادية البعد.
4. ضبط عتبة التلوث (`Contamination Threshold`) وموازنة الإنذارات الكاذبة مع معدل الالتقاط.

---

## 3. الشرح المفاهيمي والتقني المركز

### لماذا تنجح غابة العزل (`Isolation Forest`) حيث يفشل المتوسط الأحادي؟

```mermaid
flowchart LR
    OBS["قراءة متزامنة: CPU=12% و Latency=175ms"] --> UNI["فحص أحادي البعد (MAD): كل عمود داخل الحدود"]
    UNI --> MISS["تفشل في رصد الشذوذ السياقي!"]
    OBS --> ISO["Isolation Forest (تقسيمات عشوائية متعددة الأبعاد)"]
    ISO --> SHORT["مسار عزل قصير جداً -> درجة شذوذ مرتفعة"]
```

### مقارنة تقنيات كشف الشذوذ

| التقنية | البعد المدعوم | مقاومة القيم المتطرفة أثناء التدريب | الاستخدام الأمثل |
| :--- | :--- | :--- | :--- |
| `Mean ± 3*Std` | أحادي (`1D`) | ضعيفة (الشواذ ترفع `Std`) | توزيع غاوسي نظيف ومستقر |
| `Modified Z-Score (MAD)` | أحادي (`1D`) | عالية جداً (يعتمد على الوسيط) | مراقبة مؤشر مفرد سريعاً |
| `Isolation Forest` | متعدد الأبعاد | عالية (يعزل الشواذ قرب الجذر) | شذوذ سياقي وعلاقات غير خطية |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام المتوسط والانحراف المعياري القياسي لكشف الشذوذ | تضخم القيم الشاذة قيمة `Std` فتخفي نفسها (`Masking Effect`) | استخدام الوسيط و`MAD` أو `Isolation Forest` |
| إطلاق تنبيهات إنتاجية بدون معايرة نسبة الإنذارات الكاذبة (`Contamination`) | يُصاب فريق العمليات بإرهاق التنبيهات (`Alert Fatigue`) ويتجاهلها | تقييم العتبة على عينة تدقيق موسومة (`Precision / Recall`) قبل التفعيل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html) — مقارنة Isolation Forest وLocal Outlier Factor وOne-Class SVM.
- [NIST Engineering Statistics Handbook — Outlier Detection](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) — المرجع الإحصائي لاختبار Modified Z-Score المعتمد على MAD.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Decision and Classification Trees](https://www.youtube.com/watch?v=_L39rN6gz7Y) *(EN)* — *الأساس المفاهيمي لعزل القيم الشاذة عبر الأشجار.*
- [StatQuest — K-means Clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) *(EN)* — *اكتشاف النقاط الشاذة بالاعتماد على المسافة عن مراكز التجمعات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت كاشف `MAD` أحادي البعد وكاشف `IsolationForestDetector` كاملاً ببايثون القياسية، ويثبت تفوق غابة العزل على الشذوذ السياقي المرتبط بمعدل `CPU` وزمن الاستجابة.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/anomaly_detectors.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة كاشف أسوار IQR ومقارنة PR عند تغيير نسبة التلوث (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة لماذا يعني المسار الأقصر في `Isolation Tree` احتمالية شذوذ أعلى.
- [ ] التمييز بين الشذوذ النقطي والشذوذ السياقي متعدد الأبعاد.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/anomaly_detectors.py`](examples/anomaly_detectors.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-recommender-systems/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-causal-inference-overview/README.md)
