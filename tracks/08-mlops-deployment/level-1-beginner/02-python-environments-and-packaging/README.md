[⬅️ المحطة السابقة](../01-linux-and-cli-for-deployment/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-rest-serving-and-fastapi/README.md)

---

# المحطة 02 — `Python environments and packaging` | بيئات بايثون وتحزيم الحزم

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/02-python-environments-and-packaging/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — أساسيات لينكس وسطر الأوامر للنشر](../01-linux-and-cli-for-deployment/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pkg_env_resolver.py`](examples/pkg_env_resolver.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عبارة *«الكود يعمل على جهازي!»* تعني غالباً أن بيئة التطوير تحتوي حزماً قديمة أو متعارضة غير موثقة.  
في مشاريع تعلّم الآلة، يؤدي اختلاف نسخة واحدة من مكتبة حسابية أو محوّل بيانات إلى أعطال صامتة أو تغيير دقة النموذج.  
تضمن إدارة البيئات المعزولة (`venv` / `uv`) وملف **`pyproject.toml`** وملفات القفل المثبتة (`Lockfiles` مع بصمات `SHA-256`) أن يحصل خادم الإنتاج على نفس شجرة الاعتماديات بالضبط في كل بناء.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحليل قيود الإصدارات الدلالية (`SemVer`: `==` و`>=` و`<` و`~=`) ومطابقتها مع النسخ المثبتة.
2. اكتشاف تضارب الاعتماديات (`Dependency Conflicts`) بين الحزم المباشرة والحزم المتعدية (`Transitive`).
3. التحقق الآلي من جودة `pyproject.toml` باستخدام وحدة `tomllib` القياسية في بايثون `3.12`.
4. الفصل بين اعتماديات التشغيل (`runtime dependencies`) واعتماديات التطوير (`optional dev dependencies`).

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التحزيم وبناء البيئة القابلة للتكرار

```mermaid
flowchart LR
    PY["pyproject.toml<br/>Metadata + requires-python"] --> RES["Constraint Resolver<br/>SemVer Check"]
    RES --> LOCK["Pinned Lockfile<br/>Exact Version + SHA-256"]
    LOCK --> VENV["Isolated venv / Container<br/>Reproducible Build"]
```

### مقارنة صيغ ضبط الاعتماديات

| الصيغة / الملف | الدور الأساسي | أثر إهماله في الإنتاج |
| :--- | :--- | :--- |
| **`pyproject.toml`** | التعريف المعياري للحزمة، نسخة بايثون المطلوبة، والاعتماديات | تبعثر الإعدادات وصعوبة بناء الحزمة بأدوات حديثة (`pip` و`uv`) |
| **قيود `>=` مع سقف `<`** | يحدد الحد الأدنى ويحمي من الترقية الجذرية غير المتوافقة | ترقية تلقائية لإصدار رئيسي جديد تكسر واجهات الاستدلال |
| **ملف القفل + `SHA-256`** | يثبّت كل نسخة فرعية وبصمتها التشفيرية | اختلاف نتائج النموذج بين بناء اليوم وبناء الأسبوع القادم |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| كتابة اسم الحزمة دون قيد إصدار (مثل `numpy` أو `fastapi`) | يثبت البناء القادم نسخة جديدة غير مختبرة فجأة | تحديد نطاق واضح في `pyproject.toml` مع ملف قفل مثبت |
| وضع أدوات الاختبار والتنسيق (`pytest` و`black`) في الاعتماديات الأساسية | تضخم حجم حاوية الإنتاج وزيادة سطح الهجوم الأمني | نقل أدوات التطوير إلى `[project.optional-dependencies].dev` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، الاختبارات، التغليف، وتشغيل النماذج في الإنتاج.

### ب) مصادر إضافية مختارة
- [Python Packaging User Guide — Packaging Python Projects](https://packaging.python.org/en/latest/tutorials/packaging-projects/) — الدليل الرسمي لكتابة `pyproject.toml` وبناء حزم بايثون القياسية.
- [Python Docs — `venv` & `tomllib` Standard Library](https://docs.python.org/3/library/venv.html) — مرجع إنشاء البيئات الافتراضية المعزولة وقراءة ملفات TOML في بايثون 3.12.


### ج) شروحات فيديو مختارة (YouTube)
- [Elzero Web School — Mastering Python (سلسلة كاملة)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي)* — *فهم إدارة الحزم والبيئات المعزولة في بايثون.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *تحزيم الاعتمادات وتثبيت الإصدارات لضمان التطابق.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفذ التطبيق محللاً للقيود الدلالية (`SemVer`) وكاشف تعارضات لملف القفل، ثم يفحص ملف `pyproject.toml` فعلياً عبر `tomllib` للتأكد من وجود `requires-python` وفصل حزم التطوير وصحة بصمات القفل.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/pkg_env_resolver.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — دعم قيد الاستبعاد `!=` واكتشاف الحزم غير المقيدة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم معنى `~=` و`>=` و`<` و`==` في ترقيم الإصدارات الدلالي `SemVer`.
- [ ] التحقق من وجود `requires-python` وفصل حزم التطوير في `pyproject.toml`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/pkg_env_resolver.py`](examples/pkg_env_resolver.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-linux-and-cli-for-deployment/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-rest-serving-and-fastapi/README.md)
