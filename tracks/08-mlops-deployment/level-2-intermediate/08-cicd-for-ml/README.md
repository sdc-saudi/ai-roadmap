[⬅️ المحطة السابقة](../07-data-and-model-versioning/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-model-registry-and-pipelines/README.md)

---

# المحطة 08 — `CI/CD for ML` | التكامل والتسليم المستمر لتعلّم الآلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/08-cicd-for-ml/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) · [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في تطوير البرمجيات التقليدي يكفي تمرير اختبارات الوحدات وبناء الكود؛ أما في **التكامل والتسليم المستمر لتعلّم الآلة (`CI/CD for ML`)** فالتغيير لا يمس الكود فحسب، بل يشمل أيضاً **البيانات والمعاملات والأوزان**.  
لذا يجب أن تمرّ كل ترقية مرشحة عبر **بوابات فحص متدرجة (`Pipeline Gates`)**: فحص جودة الكود والاعتماديات، اختبارات عقد البيانات والسلوك، **بوابة منع تراجع المقاييس مقابل النموذج البطل الحالي (`Champion vs Challenger Gate`)**، وأخيراً اختبار الدخان (`Smoke Check`) لنقطة الاستدلال.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم ملف سير عمل `GitHub Actions` متدرج لمشاريع تعلّم الآلة يفصل الفحص السريع عن بوابة التقييم والنشر.
2. بناء **بوابة منع التراجع (`Metric Regression Gate`)** التي تقارن النموذج المرشح بالنموذج البطل في الدقة والكمون.
3. أتمتة اختبار الدخان (`Smoke Check`) بعد البناء للتحقق من استجابة `/health` و`/predict` برمز `200 OK`.
4. إيقاف خط التسليم فوراً عند فشل أي بوابة دون الوصول لمرحلة النشر.

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابات خط التكامل والتسليم المستمر (ML CI/CD Gates)

```mermaid
flowchart LR
    PR["Pull Request<br/>Code / Config / Model"] --> G1["Gate 1: Code & Workflow Lint"]
    G1 --> G2["Gate 2: Schema & Behavioral Tests"]
    G2 --> G3{"Gate 3: Regression Gate<br/>Challenger >= Champion & SLA?"}
    G3 -- "Fail" --> BLK["Block Promotion"]
    G3 -- "Pass" --> G4["Gate 4: Smoke Check -> Ready for Registry"]
```

### مقارنة CI البرمجي التقليدي مع CI/CD لتعلّم الآلة

| البوابة / العنصر | CI برمجي تقليدي | CI/CD لتعلّم الآلة |
| :--- | :--- | :--- |
| **محفّزات التشغيل** | تعديل الكود فقط (`src/`) | تعديل الكود، ملف الإعدادات، أو وسم البيانات/النموذج |
| **بوابة الجودة الحاسمة** | `Unit & Integration Tests` | اختبار البيانات + السلوك + مقارنة المقاييس ضد `Champion` |
| **معيار الرفض** | خطأ برمجي أو فشل تأكيد | تراجع `F1`، تجاوز سقف زمن الاستجابة `P95`، أو فشل فحص الدخان |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| اعتماد عتبة نجاح ثابتة دون مقارنتها بالنموذج البطل الحالي | قد ينشر نموذج جديد أضعف من النسخة العاملة في الإنتاج | مقارنة المرشح مباشرة بقياسات `Champion` وميزانية الكمون (`P95`) |
| تشغيل التدريب الكامل على ملايين الصفوف في كل تعديل صغير داخل PR | بطء خط التكامل المستمر (`CI`) لعشرات الساعات وتعطيل المطورين | تقسيم الفحص: اختبارات حتمية سريعة عند كل PR وتدريب أوسع بعد الدمج |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، تتبع التجارب، الاختبارات، وأتمتة نشر النماذج.

### ب) مصادر إضافية مختارة
- [GitHub Actions Docs — Understanding GitHub Actions](https://docs.github.com/en/actions/learn-github-actions/understanding-github-actions) — المرجع الرسمي لتصميم سير العمل والمهام وبوابات البيئة في GitHub.
- [CML — Continuous Machine Learning Documentation](https://cml.dev/doc) — منهجية أتمتة تقييم النماذج وتقارير المقاييس داخل طلبات الدمج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — *أتمتة الاختبارات والتحقق عند الدفع عبر GitHub وخطوط CI/CD.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *دمج فحوصات جودة النماذج داخل بوابات التسليم المستمر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يضم التطبيق ملف سير العمل [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml)، ومشغّل بوابات التكامل المستمر (`CI`) [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) الذي ينفذ المراحل الأربع المتسلسلة ويختبر نموذجاً مرشحاً ناجحاً وآخر راسباً بسبب تراجع الدقة وبطء الكمون.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ml_ci_runner.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة منع تسرب البيانات (`Data Leakage Gate`) في خط التكامل المستمر `CI` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم تسلسل البوابات الأربع قبل السماح بترقية النموذج.
- [ ] التحقق من مقارنة النموذج المرشح مع النموذج البطل (`Champion`) وليس عتبة عشوائية معزولة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-data-and-model-versioning/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-model-registry-and-pipelines/README.md)
