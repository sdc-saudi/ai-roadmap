[⬅️ المحطة السابقة](../02-python-environments-and-packaging/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-docker-fundamentals/README.md)

---

# المحطة 03 — `REST serving and FastAPI` | تقديم النماذج عبر REST و FastAPI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/03-rest-serving-and-fastapi/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — بيئات بايثون وتحزيم الحزم](../02-python-environments-and-packaging/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rest_serving_sim.py`](examples/rest_serving_sim.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تحويل النموذج من دالة محلية إلى خدمة إنتاجية يبدأ بتعريف واجهة برمجة قياسية (**REST API**) تعتمد على عقد بيانات صارم (**Schema Validation**) وفصل واضح بين فحص الحياة (`Liveness`)، الجاهزية (`Readiness`)، والاستدلال (`Inference`).  
نمط **FastAPI + Pydantic** يفرض فحص الأنواع قبل وصول المدخلات للنموذج، ويرد برموز حالة HTTP معيارية (`200 OK` و`422 Unprocessable Entity` و`503 Service Unavailable`) بدلاً من سقوط الخادم بأخطاء `500` غامضة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التفريق بين مساري `/health` (حياة العملية) و`/ready` (جاهزية النموذج المحمّل في الذاكرة).
2. تطبيق التحقق الصارم من المخطط (`Schema Validation`) لرفض القيم غير المنتهية (`NaN`/`Inf`) أو النصوص والأبعاد الخاطئة برمز `422`.
3. تغليف الاستدلال في موجه REST نظيف يعيد زمن الاستجابة ونسخة النموذج ضمن استجابة JSON قياسية.
4. اختبار المسارات داخل الذاكرة (`In-Process TestClient`) دون الحاجة لفتح منافذ شبكة أو خادم خارجي.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة الطلب داخل خدمة REST لتقديم النماذج

```mermaid
flowchart LR
    REQ["HTTP Request<br/>POST /predict"] --> RDY{"Model Loaded?"}
    RDY -- "No" --> S503["503 Service Unavailable"]
    RDY -- "Yes" --> VAL{"Schema Valid?<br/>4 finite floats"}
    VAL -- "No" --> S422["422 Unprocessable Entity"]
    VAL -- "Yes" --> INF["Run Inference + Measure ms"]
    INF --> S200["200 OK (JSON Prediction)"]
```

### رموز حالة HTTP الأساسية في خدمات النماذج

| رمز الحالة | المسار أو السبب | الدلالة التشغيلية للموازن (`Load Balancer`) |
| :---: | :--- | :--- |
| **`200 OK`** | `/health` أو `/ready` جاهز أو `/predict` ناجح | الخدمة سليمة وجاهزة لاستقبال الطلبات |
| **`422 Unprocessable Entity`** | خطأ في نوع المدخلات أو عدد الخصائص أو `NaN` | خطأ من جهة العميل ولا يسبب إعادة تشغيل الحاوية |
| **`503 Service Unavailable`** | النموذج لم يُحمّل بعد عند استدعاء `/ready` أو `/predict` | يؤخر توجيه الزيارات للحاوية حتى يكتمل التحميل |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| دمج `/health` و`/ready` في نقطة واحدة ترجع `200` دائماً | يرسل الموازن طلبات استدلال قبل تحميل الأوزان فتفشل جميعاً | فصل `/health` للعملية عن `/ready` المرتبط بحالة تحميل النموذج |
| تمرير `NaN` أو قائمة خصائص بطول مختلف مباشرة إلى النموذج | استثناء `500` غير مفسّر أو تنبؤات فاسدة | فرض تحقق صارم على الطول والنطاق و`math.isfinite` وإرجاع `422` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، الاختبارات، التغليف، وتشغيل النماذج في الإنتاج.

### ب) مصادر إضافية مختارة
- [FastAPI Official Documentation — First Steps & Request Body](https://fastapi.tiangolo.com/tutorial/first-steps/) — المرجع الرسمي لتصميم المسارات والتوثيق التلقائي والتحقق من المدخلات.
- [MDN Web Docs — HTTP Response Status Codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Status) — الدليل المعياري لرموز الاستجابة `200` و`422` و`503` وتطبيقاتها.


### ج) شروحات فيديو مختارة (YouTube)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *بناء خدمة تنبؤ سريعة بالاعتماد على FastAPI والتحقق من المخطط.*
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *أساسيات عقود REST وحالات الاستجابة للخوادم.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت موجّه REST يشبه بنية FastAPI بالكامل بمكتبات بايثون القياسية: يدير حالة الجاهزية (`/health` و`/ready`)، يتحقق من مخطط الطلب (`/predict`) مع رموز `200 / 422 / 503`، ويختبرها عبر عميل اختبارات داخل الذاكرة دون فتح أي منفذ شبكة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/rest_serving_sim.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مسار `/predict/batch` وتمرير `X-Request-ID` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز العملي بين فحص الحياة `/health` وفحص الجاهزية `/ready`.
- [ ] التحقق الصارم من المخطط وإرجاع `422` و`503` بدلاً من أخطاء `500`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rest_serving_sim.py`](examples/rest_serving_sim.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-python-environments-and-packaging/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-docker-fundamentals/README.md)
