[⬅️ المحطة السابقة](../15-architecture-and-scalability/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-reliability-and-load-testing/README.md)

---

# المحطة 16 — `CI/CD and containers` | التكامل والتسليم المستمر والحاويات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/16-cicd-and-containers/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 15 — المعمارية وقابلية التوسع](../15-architecture-and-scalability/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/Dockerfile.reference`](examples/Dockerfile.reference) · [`examples/ci_gate_check.py`](examples/ci_gate_check.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تحديث كود الذكاء الاصطناعي يدوياً على الخادم وصفة مؤكدة للأعطال!  
يضمن **التكامل والتسليم المستمر (`CI/CD`)** مع **الحاويات (`Docker Containers`)** أن تعمل الخدمة بنفس الاعتماديات الدقيقة في كل بيئة، وأن يمرّ كل تعديل (في الكود أو في الأوامر (`Prompts`)) تلقائياً عبر بوابات فحص صارمة (`Unit Tests`، و`AI Eval Regression Gate`، و`Dockerfile Security Check`) قبل النشر.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. كتابة ملف `Dockerfile` إنتاجي آمن: تثبيت نسخة الصورة الأساسية، مستخدم غير جذري (`Non-root User`)، ترتيب الطبقات (`Layer Caching`)، و`HEALTHCHECK`، دون أي مفاتيح أسرار داخل الصورة.
2. بناء بوابة فحص آلية (`CI Gate`) تفحص ملف `Dockerfile` وتمنع نشر تعديلات Prompts تسببت في تراجع الجودة.
3. التمييز بين اختبارات الوحدات السريعة (`Deterministic Mock CI`) واختبارات التكامل الحية (`Live Canary Evals`).
4. تجنّب الأخطاء الأمنية والحجمية الشائعة في حاويات تطبيقات بايثون والذكاء الاصطناعي.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط التكامل والتسليم المستمر لتطبيقات الذكاء الاصطناعي

```mermaid
flowchart LR
    PR["Pull Request (Code / Prompt)"] --> LINT["1. Lint + Unit Tests"]
    LINT --> EVAL["2. Offline Prompt/RAG Eval Gate"]
    EVAL --> DOCKER["3. Build & Audit Docker Image<br/>(Non-root, No Secrets)"]
    DOCKER --> DEPLOY["4. Staged Production Rollout"]
```

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الخطير في الإنتاج | الحل الصحيح |
| :--- | :--- | :--- |
| تشغيل الحاوية كمستخدم `root` أو تمرير `ENV OPENAI_API_KEY=...` داخل `Dockerfile` | تسريب المفتاح في طبقات الصورة وصلاحيات خطرة عند الاختراق | إنشاء `USER appuser` وحقن الأسرار وقت التشغيل عبر Secret Manager |
| نسخ الكود `.` قبل `pip install -r requirements.txt` | إبطال Docker Cache وإعادة تثبيت كل الحزم عند تعديل سطر كود | نسخ `requirements.txt` وتثبيتها أولاً، ثم `COPY src/` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — نشر خدمات الذكاء الاصطناعي وتكاملها.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — أتمتة اختبارات التحقق في السلاسل البرمجية.

### ب) مصادر إضافية مختارة
- [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/) — المرجع الرسمي لترتيب الطبقات، Non-root، وتقليل حجم الصور.
- [GitHub Actions — Building & Testing Python](https://docs.github.com/en/actions/automating-builds-and-tests/building-and-testing-python) — أتمتة اختبارات بايثون عند كل Pull Request.


### ج) شروحات فيديو مختارة (YouTube)
- [Fullstack Yazan — Docker من الصفر حتى الاحتراف](https://www.youtube.com/watch?v=LxGKOm313IU) *(عربي)* — *شرح عربي متكامل لبناء الحاويات وتشغيل الخدمات.*
- [freeCodeCamp.org — Docker Tutorial for Beginners (DevOps Course)](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — *تحزيم التطبيقات داخل Docker وإعداد خطوط التشغيل.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يضم التطبيق ملف [`examples/Dockerfile.reference`](examples/Dockerfile.reference) الإنتاجي، وسكربت [`examples/ci_gate_check.py`](examples/ci_gate_check.py) الذي يدقّق آلياً في أمان وبنية `Dockerfile` ويمرر حزمة التقييم عبر بوابة التكامل المستمر (`CI`).

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/ci_gate_check.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص ترتيب الطبقات (`Layer Caching`) داخل `audit_dockerfile()` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم قواعد أمان صور Docker (`Non-root`، و`Pinned Base Image`، و`No Secrets`، و`HEALTHCHECK`).
- [ ] دمج اختبارات التقييم (`Eval Gate`) داخل مسار التكامل المستمر (`CI`) قبل النشر.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ci_gate_check.py`](examples/ci_gate_check.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../15-architecture-and-scalability/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-reliability-and-load-testing/README.md)
