[⬅️ المحطة السابقة](../03-rest-serving-and-fastapi/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-testing-and-reproducibility/README.md)

---

# المحطة 04 — `Docker fundamentals` | أساسيات الحاويات Docker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/04-docker-fundamentals/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — تقديم النماذج عبر REST و FastAPI](../03-rest-serving-and-fastapi/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/Dockerfile.reference`](examples/Dockerfile.reference) · [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الحاويات (**Docker Containers**) تحل مشكلة اختلاف البيئات نهائياً بتغليف نظام التشغيل المصغّر، ومفسّر بايثون، والاعتماديات، وكود الخدمة في صورة واحدة غير قابلة للتغيير (`Immutable Image`).  
لكن كتابة `Dockerfile` عشوائي قد تُنتج صورة متضخمة بحجم يتجاوز `1.2 GB`، تعيد تثبيت المكتبات عند كل تعديل سطر، وتشغّل الخدمة بصلاحيات `root` الخطرة؛ وهنا يأتي دور **البناء متعدد المراحل (`Multi-Stage Build`)** وترتيب الطبقات الذكي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. كتابة `Dockerfile` متعدد المراحل (`Builder -> Slim Runtime`) لتقليص حجم الصورة وإزالة أدوات البناء من الإنتاج.
2. تسريع البناء عبر **ترتيب ذاكرة الطبقات (`Layer Caching`)**: نسخ وتثبيت `requirements.txt` قبل نسخ كود التطبيق.
3. تأمين الحاوية عبر تثبيت الوسم المحدد (`Pinned Tag`)، ومستخدم غير جذري (`Non-root USER`)، و`HEALTHCHECK`، ومنع تضمين الأسرار.
4. إعداد ملف `.dockerignore` وتقدير الأثر الحجمي لكل قرار داخل الصورة.

---

## 3. الشرح المفاهيمي والتقني المركز

### بنية البناء متعدد المراحل (Multi-Stage Docker Build)

```mermaid
flowchart LR
    S1["Stage 1: Builder<br/>python:3.12.10-slim<br/>COPY requirements.txt + pip install --prefix=/install"] -->|"COPY --from=builder /install"| S2["Stage 2: Runtime<br/>python:3.12.10-slim + Non-root appuser"]
    CODE["COPY app/ + .dockerignore"] --> S2
    S2 --> HC["HEALTHCHECK + EXPOSE 8000"]
```

### ممارسات بناء صور Docker الإنتاجية

| القاعدة الهندسية | الممارسة الصحيحة | الخطأ الشائع |
| :--- | :--- | :--- |
| **تثبيت الصورة الأساسية** | `FROM python:3.12.10-slim` | `FROM python:latest` (يتغير تلقائياً ويكسر التوافق) |
| **ترتيب الطبقات** | `COPY requirements.txt` -> `pip install` -> `COPY app/` | `COPY . .` ثم `pip install` (يعيد التثبيت كل مرة) |
| **الأمان والصلاحيات** | `USER appuser` وحقن الأسرار وقت التشغيل | العمل بصلاحيات `root` أو كتابة `ENV API_KEY=...` داخل الصورة |
| **استبعاد الملفات** | `.dockerignore` يستبعد `.git` و`.venv` و`.env` و`__pycache__` | إرسال مئات الميجابايت من التاريخ والبيانات المؤقتة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، الاختبارات، التغليف، وتشغيل النماذج في الإنتاج.

### ب) مصادر إضافية مختارة
- [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/build/building/best-practices/) — الدليل الرسمي لترتيب الطبقات، تقليل الحجم، وتأمين الحاويات.
- [Docker Docs — Multi-stage Builds](https://docs.docker.com/build/building/multi-stage/) — شرح تفصيلي لفصل مرحلة البناء عن صورة التشغيل النهائية.


### ج) شروحات فيديو مختارة (YouTube)
- [Fullstack Yazan — Docker من الصفر حتى الاحتراف](https://www.youtube.com/watch?v=LxGKOm313IU) *(عربي)* — *شرح عربي متسلسل لبناء صور Docker وتشغيل الحاويات.*
- [Technopydia — دورة Docker الكاملة بالعربي](https://www.youtube.com/watch?v=Ja6FgRSLorU) *(عربي)* — *دورة عربية عملية في الحاويات وملفات Dockerfile.*
- [freeCodeCamp.org — Docker Tutorial for Beginners (DevOps Course)](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — *أفضل ممارسات بناء الحاويات الخفيفة للتشغيل الإنتاجي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يتضمن التطبيق ملف [`examples/Dockerfile.reference`](examples/Dockerfile.reference) متعدد المراحل، ومدقق [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) الذي يفحص القواعد الأمنية وهندسة الطبقات وملف `.dockerignore` ويقدّر حجم الصورة الناتجة بالميجابايت.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/dockerfile_linter.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص `apt-get` وتشديد قاعدة التنظيف في مدقق Docker (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم أثر ترتيب `COPY requirements.txt` قبل `COPY app/` على زمن البناء.
- [ ] التحقق من وجود مستخدم غير جذري (`Non-root`)، ووسم إصدار مثبت، و`.dockerignore`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-rest-serving-and-fastapi/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-testing-and-reproducibility/README.md)
