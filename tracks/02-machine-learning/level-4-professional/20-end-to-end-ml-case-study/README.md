[⬅️ المحطة السابقة](../19-production-model-validation/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى ➡️](../project-reproducible-model-validation-package/README.md)

---

# المحطة 20 — `End-to-end ML case study` | دراسة حالة شاملة لتعلّم الآلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/20-end-to-end-ml-case-study/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق شامل + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — التحقق من النماذج في بيئة الإنتاج](../19-production-model-validation/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/e2e_churn_case_study.py`](examples/e2e_churn_case_study.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تربط هذه المحطة الختامية جميع مهارات المسار من المحطة `01` إلى `19` داخل دراسة حالة واقعية متكاملة: **التنبؤ بتسرب عملاء خدمة سحابية (`B2B SaaS Customer Churn`)**.

يمر النظام عبر سبع مراحل متسلسلة ومنضبطة: صياغة المشكلة ومصفوفة التكلفة، تقسيم المجموعات الآمن، المعالجة داخل حيز التدريب فقط، المقارنة أمام خط الأساس، تحسين عتبة التكلفة، تفسير الأهمية وتدقيق الشرائح، وبصمة البيانات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ربط كافة مراحل دورة حياة تعلّم الآلة (`Framing -> Split -> Prep -> Train -> Threshold -> Explain -> Audit`) في نظام واحد.
2. تطبيق تقسيم المجموعات الآمن (`Train / Calibration / Test`) مع التحقق من انعدام تداخل العملاء.
3. موازنة تكلفة فقدان العميل (`FN=120`) مقابل تكلفة عرض الاحتفاظ (`FP=15`) عند اختيار العتبة.
4. توليد تقرير تدقيق يشمل `dataset_sha`، و`ROC-AUC`، و`Permutation Importance`، ودقة الشرائح (`SMB` vs `Enterprise`).

---

## 3. الشرح المفاهيمي والتقني المركز

### خارطة النظام المتكامل من النهاية إلى النهاية (`End-to-End ML System`)

```mermaid
flowchart LR
    S1["1. Cost Matrix (FN=120, FP=15)"] --> S2["2. Group Split (SHA-256)"]
    S2 --> S3["3. Train-Only Scaling"]
    S3 --> S4["4. Model vs Dummy Baseline"]
    S4 --> S5["5. Cost-Optimal Threshold (Cal Set)"]
    S5 --> S6["6. Permutation Imp + Segment Audit + SHA-256"]
```

### قائمة المراجعة المعمارية للحالة الدراسية

| المرحلة | الضابط المطبّق في الكود | أثره على موثوقية المنتج |
| :--- | :--- | :--- |
| **البيانات والتقسيم** | عزل معرّف العميل `cid` وبصمة `SHA-256` | يمنع تفاؤل الاختبار الزائف ويعزز القابلية للتكرار |
| **ضبط العتبة** | مسح العتبات على شريحة `Calibration` المعزولة | يحمي مجموعة `Test` من الإفراط في الضبط ويخفّض الخسارة المالية |
| **التفسير والشرائح** | حساب `Permutation Importance` ودقة `SMB` و`Enterprise` | يكشف أي انحياز أو تراجع في شريحة قبل الاعتماد |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ضبط عتبة التكلفة على مجموعة `Test` النهائية ثم إعلان نتيجتها كأداء متوقع | يُفقد مجموعة الاختبار حيادها تماماً | تخصيص شريحة `Calibration` مستقلة لضبط العتبة والمعايرة |
| إغفال قياس الفارق أمام `Dummy Baseline` في نهاية خط الأنابيب | قد لا يبرر تحسن طفيف كلفة تشغيل وصيانة النموذج | تثبيت بوابة مقارنة إلزامية مع خط الأساس في تقرير الإخراج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Google — Rules of Machine Learning (End-to-End Best Practices)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد العملية الثلاث والأربعون لبناء أنظمة تعلّم آلة ناضجة من الفكرة إلى المراقبة.
- [Made With ML — Production ML Systems Guide](https://madewithml.com/) — دليل هندسي مفتوح لربط النمذجة بالتحقق والتشغيل الإنتاجي المتكامل.

### ب) مصادر إضافية مختارة
- [Google — Rules of Machine Learning (End-to-End Best Practices)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد العملية الثلاث والأربعون لبناء أنظمة تعلّم آلة ناضجة من الفكرة إلى المراقبة.
- [Made With ML — End-to-End ML Systems](https://madewithml.com/) — منهجية هندسية شاملة لدمج البيانات والتدريب والاختبار والتقييم.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *مشروع متكامل يربط تجهيز البيانات والتدريب والتقييم والنشر.*
- [StatQuest — Machine Learning (قائمة تشغيل شاملة، 106 دروس)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN)* — *شرح منهجي لخوارزميات تعلّم الآلة والتقييم والتحقق والإحصاء التطبيقي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل السكربت دراسة الحالة الشاملة كاملةً ببايثون القياسية في أقل من ثانية ويطبع التقرير التنفيذي الموثّق مع اجتياز جميع الفحوصات.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/e2e_churn_case_study.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص PSI بين التدريب والاختبار ومقارنة النموذج مع Gradient Boosting (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تتبّع كل مرحلة من المراحل المتكاملة في دراسة الحالة دون أي تسرب بيانات.
- [ ] التحقق من توافق العتبة الاقتصادية مع مصفوفة التكلفة المعرّفة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/e2e_churn_case_study.py`](examples/e2e_churn_case_study.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**المشروع الختامي للمسار**](../project-reproducible-model-validation-package/README.md).

---

[⬅️ المحطة السابقة](../19-production-model-validation/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى ➡️](../project-reproducible-model-validation-package/README.md)
