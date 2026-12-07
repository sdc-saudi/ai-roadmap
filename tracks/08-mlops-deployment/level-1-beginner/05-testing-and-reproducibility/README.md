[⬅️ المحطة السابقة](../04-docker-fundamentals/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-dockerized-model-api/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-experiment-tracking/README.md)

---

# المحطة 05 — `Testing and reproducibility` | الاختبارات وقابلية التكرار

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/05-testing-and-reproducibility/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 04 — أساسيات الحاويات Docker](../04-docker-fundamentals/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في البرمجيات التقليدية يكفي اختبار الدوال (`Unit Tests`)؛ أما في أنظمة تعلّم الآلة فقد يكون الكود خالياً تماماً من أخطاء الصياغة بينما ينتج النموذج تنبؤات كارثية بسبب تغيّر مخطط البيانات أو فقدان البذرة العشوائية (`Random Seed`).  
يجمع **هرم اختبارات تعلّم الآلة (`ML Test Pyramid`)** بين اختبارات عقد البيانات (`Data Schema`)، والاختبارات السلوكية (`Invariance & Directional Tests`)، وإثبات **قابلية التكرار الحتمية (`Deterministic Reproducibility`)** عبر بصمة `SHA-256`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. كتابة اختبارات عقد البيانات (`Data Contract Tests`) لاكتشاف الأعمدة الناقصة و`NaN` والقيم الخارجة عن النطاق.
2. تصميم اختبارات سلوكية للنموذج: **اختبار الثبات (`Invariance Test`)** و**اختبار الاتجاه (`Directional Expectation Test`)**.
3. تثبيت البذور العشوائية (`random.Random(42)`) وحساب بصمة `SHA-256` لمخرجات التدريب المنسّقة.
4. إثبات التطابق التام بايت-ببايت عبر تشغيلين مستقلين، وكشف أي تغيير في البذرة فوراً.

---

## 3. الشرح المفاهيمي والتقني المركز

### هرم اختبارات تعلّم الآلة وقابلية التكرار

```mermaid
flowchart BT
    L1["1. Data & Schema Unit Tests<br/>Types, Bounds, No NaN/Inf"] --> L2["2. Behavioral Tests<br/>Invariance + Directional Monotonicity"]
    L2 --> L3["3. Reproducibility Gate<br/>Seed=42 + Canonical JSON SHA-256 Match"]
```

### مقارنة أنواع الاختبارات في أنظمة ML

| نوع الاختبار | ماذا يتحقق منه؟ | مثال تطبيقي |
| :--- | :--- | :--- |
| **اختبار العقد (`Data Schema`)** | سلامة المدخلات قبل دخول النموذج | رفض `error_rate = 1.5` أو وجود `NaN` |
| **اختبار الثبات (`Invariance`)** | تغيير صفة غير مؤثرة لا يغيّر التنبؤ | تغيير `region_tag` يبقي درجة الخطورة متطابقة |
| **اختبار الاتجاه (`Directional`)** | تغير متوقع للمخرجات عند زيادة عامل خطر | ارتفاع `error_rate` من `0.01` إلى `0.30` يرفع احتمال الخطر |
| **اختبار التكرار (`Reproducibility`)** | ثبات الأوزان عند إعادة التدريب بنفس البيانات | تطابق `SHA-256` لأوزان التشغيل الأول والثاني مع `seed=42` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء بفحص دقة النموذج الإجمالية دون اختبارات سلوكية | تمرّ انحيازات خطرة أو تناقضات منطقية مع بعض المدخلات | إضافة اختبارات `Invariance` و`Directional` في كل طلب دمج |
| استخدام العشوائية العامة دون تمرير كائن بذرة معزول (`Random(42)`) | تتغير الأوزان في كل إعادة تدريب ويستحيل التدقيق | تثبيت البذرة وتسجيل بصمة `SHA-256` للمخرج النهائي |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، الاختبارات، التغليف، وتشغيل النماذج في الإنتاج.

### ب) مصادر إضافية مختارة
- [Google Research — The ML Test Score Rubric](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — المعيار الهندسي لاختبار البيانات والنماذج والبنية التحتية في الإنتاج.
- [Made With ML — Testing ML Systems](https://madewithml.com/courses/mlops/testing/) — أمثلة عملية لاختبارات الثبات والاتجاه واختبارات الكود في مشاريع تعلّم الآلة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *كتابة الاختبارات الآلية لنماذج تعلّم الآلة وضمان التكرار.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *دور الاختبارات الحتمية في منع أعطال النشر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفذ السكربت هرم الاختبارات الكامل على مصنف مخاطر النشر: يدرّب النموذج مرتين ببذرة `random.Random(42)` ويثبت تطابق بصمة `SHA-256` للأوزان، ثم يشغّل اختبارات عقد البيانات، والثبات، والاتجاهية، ويرفض تغيير البذرة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ml_test_pyramid.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة اختبار شرائح التشغيل وفحص عدم استقرار البذرة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين اختبارات البيانات والاختبارات السلوكية واختبارات قابلية التكرار.
- [ ] التحقق من تطابق بصمة `SHA-256` عبر تشغيلين مستقلين بنفس البذرة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لبناء [مشروع المستوى المبتدئ — `Dockerized model API`](../project-dockerized-model-api/README.md) قبل الانتقال إلى [المحطة 06](../../level-2-intermediate/06-experiment-tracking/README.md).

---

[⬅️ المحطة السابقة](../04-docker-fundamentals/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-dockerized-model-api/README.md) · [المحطة التالية ➡️](../../level-2-intermediate/06-experiment-tracking/README.md)
