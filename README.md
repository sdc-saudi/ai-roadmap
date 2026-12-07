<p align="center">
  <img src="assets/banner.svg" alt="SDC AI Roadmap — خريطة طريق الذكاء الاصطناعي" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Tracks-8-0B2E26?style=for-the-badge" alt="8 Tracks" />
  <img src="https://img.shields.io/badge/Stations-169-145A46?style=for-the-badge" alt="169 Stations" />
  <img src="https://img.shields.io/badge/Projects-32-B8F27C?style=for-the-badge&labelColor=0B2E26" alt="32 Projects" />
  <img src="https://img.shields.io/badge/Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab Ready" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--SA%204.0-2E7D32?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <strong><a href="START-HERE.md">🚀 ابدأ هنا</a></strong> ·
  <strong><a href="00-station-zero/README.md">🧭 محطة صفر</a></strong> ·
  <strong><a href="PROGRESS-TRACKER.md">✅ متتبع التقدم</a></strong> ·
  <strong><a href="CERTIFICATIONS.md">🎓 الشهادات</a></strong> ·
  <strong><a href="docs/SDC_AI_Roadmaps_WideRoad_Final.pdf">📄 ملف الـ PDF الرسمي</a></strong> ·
  <strong><a href="CONTRIBUTING.md">🤝 المساهمة</a></strong>
</p>

---

# خريطة طريق الذكاء الاصطناعي — SDC AI Roadmap

> **«نتعلم مما نبني، ونبني مما نتعلم — Learn / Build / Share»**  
> مشروع مفتوح المصدر من **لجنة الذكاء الاصطناعي — المجتمع السعودي للمطورين (SDC)** لتحويل خريطة الطريق الرسمية إلى منهج تطبيقي متكامل سهل الوصول: كل محطة تجمع لك **النبذة، الأهداف، الشرح المركّز، المصادر المنتقاة، دفتر Google Colab، الأمثلة العملية، وواجب تطبيقي خفيف**.

---

## كيف تبدأ في 3 دقائق؟

اختر نقطة انطلاقك مباشرة بناءً على خلفيتك الحالية وهدفك:

| وضعك أو هدفك الحالي | من أين تبدأ؟ | المسار المقترح بعده |
| :--- | :--- | :--- |
| مبتدئ في Python أو Git أو أساسيات الذكاء الاصطناعي | [**محطة صفر (`00-station-zero`)**](00-station-zero/README.md) | ثم اختر المسار `01` أو `02` أو `07` |
| مطوّر برمجيات تريد بناء تطبيقات وخدمات ذكاء اصطناعي وRAG | [**`01` هندسة الذكاء الاصطناعي**](tracks/01-ai-engineering/README.md) | ثم `04` أو `05` أو `08` |
| مهتم ببناء النماذج التنبؤية وتحليل الأنماط وتعلّم الآلة | [**`02` تعلّم الآلة**](tracks/02-machine-learning/README.md) | ثم `03` أو `07` |
| متقن لأساسيات ML وتريد التعمق في الشبكات العصبية وPyTorch | [**`03` التعلّم العميق**](tracks/03-deep-learning/README.md) | ثم `04` أو `06` |
| شغوف بالنماذج اللغوية الكبيرة (LLMs) وRAG والضبط الدقيق | [**`04` اللغة والذكاء التوليدي**](tracks/04-nlp-generative-ai/README.md) | ثم `01` أو `03` |
| تريد تصميم وكلاء أذكياء (Agents) بأدوات وMCP وتنسيق متعدد | [**`05` الوكلاء الأذكياء**](tracks/05-agentic-ai/README.md) | ثم `01` أو `04` |
| مهتم بمعالجة الصور والفيديو وكشف الأجسام والـ VLMs | [**`06` الرؤية الحاسوبية**](tracks/06-computer-vision/README.md) | ثم `03` أو `04` |
| تحلل البيانات وتبني لوحات المؤشرات وتجري اختبارات A/B | [**`07` علم البيانات والتحليل**](tracks/07-data-science-analytics/README.md) | ثم `02` |
| تريد نشر النماذج وتشغيلها في الإنتاج مع Docker وCI/CD ومراقبة | [**`08` النشر وعمليات التعلّم الآلي**](tracks/08-mlops-deployment/README.md) | ثم `01` |

### خريطة اختيار المسار التفاعلية

```mermaid
flowchart TD
    START["أين تبدأ رحلتك؟"] --> Q1{"هل تتقن Python + Git؟"}
    Q1 -- "لا / أحتاج مراجعة" --> SZ["🧭 محطة صفر (10 وحدات تأسيسية)"]
    Q1 -- "نعم" --> Q2{"ما هدفك الرئيسي؟"}
    SZ --> Q2

    Q2 -- "تطبيقات LLM & RAG" --> T1["01 هندسة الذكاء الاصطناعي (19 محطة)"]
    Q2 -- "تعلّم الآلة والبيانات" --> T2["02 تعلّم الآلة (20 محطة)"]
    Q2 -- "تحليل البيانات وBI" --> T7["07 علم البيانات والتحليل (20 محطة)"]
    Q2 -- "الوكلاء الأذكياء وMCP" --> T5["05 الوكلاء الأذكياء (20 محطة)"]
    Q2 -- "النماذج اللغوية وLoRA" --> T4["04 اللغة والذكاء التوليدي (20 محطة)"]
    Q2 -- "الشبكات العصبية العميقة" --> T3["03 التعلّم العميق (20 محطة)"]
    Q2 -- "الصور والفيديو" --> T6["06 الرؤية الحاسوبية (20 محطة)"]
    Q2 -- "الإنتاج والنشر MLOps" --> T8["08 النشر وعمليات التعلّم الآلي (20 محطة)"]
```

> 👉 للحصول على شرح تفصيلي لكيفية المذاكرة وتشغيل دفاتر Colab وحل الواجبات: اقرأ [**دليل العضو الجديد (`START-HERE.md`)**](START-HERE.md).

---

## محطة صفر — الأساس المشترك (`00-station-zero`)

ليست جميع مهارات محطة صفر مطلوبة في كل مسار؛ قُسّمت إلى **10 وحدات** واضحة:
- **6 وحدات إلزامية لجميع المسارات:** بيئات التطوير · Python · Git & GitHub · التوثيق والكتابة التقنية · أساسيات الذكاء الاصطناعي · الذكاء الاصطناعي المسؤول والأمن.
- **وحدة إلزامية لمسارات التطبيق:** APIs & JSON.
- **3 وحدات حسب الحاجة:** NumPy & Pandas · SQL & databases · Data visualization.

➡️ **[استكشف محطة صفر واختبار تحديد المستوى السريع](00-station-zero/README.md)**

---

## جدول المسارات الثمانية

يتألف كل مسار من **4 مستويات** (*مبتدئ ← متوسط ← متقدم ← محترف*)، وينتهي كل مستوى بمشروع تطبيقي وشهادة مقترحة:

| # | المسار | Track | قبل البدء (Prerequisites) | المحطات | المشاريع | المرحلة |
| :-: | :--- | :--- | :--- | :-: | :-: | :---: |
| **01** | [**هندسة الذكاء الاصطناعي**](tracks/01-ai-engineering/README.md) | AI Engineering | `Python + Git + APIs` | 19 | 4 | `Phase 2` |
| **02** | [**تعلّم الآلة**](tracks/02-machine-learning/README.md) | Machine Learning | `Python + data handling` | 20 | 4 | `Phase 3` |
| **03** | [**التعلّم العميق**](tracks/03-deep-learning/README.md) | Deep Learning | `Python + ML concepts` | 20 | 4 | `Phase 3` |
| **04** | [**اللغة والذكاء التوليدي**](tracks/04-nlp-generative-ai/README.md) | NLP & Generative AI | `Python + ML basics` | 20 | 4 | `Phase 4` |
| **05** | [**الوكلاء الأذكياء**](tracks/05-agentic-ai/README.md) | Agentic AI | `Python + APIs + LLM basics` | 20 | 4 | `Phase 4` |
| **06** | [**الرؤية الحاسوبية**](tracks/06-computer-vision/README.md) | Computer Vision | `Python + image basics` | 20 | 4 | `Phase 4` |
| **07** | [**علم البيانات والتحليل**](tracks/07-data-science-analytics/README.md) | Data Science & Analytics | `Python or SQL` | 20 | 4 | `Phase 3` |
| **08** | [**النشر وعمليات التعلّم الآلي**](tracks/08-mlops-deployment/README.md) | MLOps & AI Deployment | `Python + Git + Linux + model lifecycle` | 20 | 4 | `Phase 5` |

---

## ماذا ستجد داخل كل محطة؟

لتحقيق التوازن بين **سهولة الوصول** و**دسامة المحتوى التطبيقي**، تلتزم كل محطة بهيكل موحد من 4 ركائز:

1. **نبذة، أهداف، وشرح عملي مركّز (`README.md`):** يوضح المشكلة الهندسية، والمفاهيم الأساسية، والأخطاء الشائعة في الإنتاج، مع أزرار تنقل سريعة (`المحطة السابقة` / `فهرس المسار` / `المحطة التالية`).
2. **مصادر تعليمية منتقاة:** تجمع بين المراجع المعتمدة في ملف الـ PDF الرسمي ومصادر تقنية دقيقة مخصصة لموضوع المحطة فقط.
3. **تطبيق تفاعلي + أمثلة (`notebook.ipynb` + `examples/`):** زر **`Open in Colab`** للتشغيل المجاني الفوري بدون إعداد معقد، مع أمثلة كود نظيفة قابلة للتشغيل محلياً.
4. **واجب خفيف (`assignment.md`):** تمرين تطبيقي قصير (15–30 دقيقة) مع معايير نجاح واضحة وتحقق ذاتي لتثبيت المهارة قبل الانتقال.

---

## خريطة البناء المرحلي (Build Roadmap)

يُبنى المستودع على مراحل منضبطة الجودة انطلاقاً من ملف البيانات الموحد [`curriculum.yaml`](curriculum.yaml):

| المرحلة | النطاق | الحالة |
| :--- | :--- | :---: |
| **Phase 0** | البنية المعمارية، الهوية، [`curriculum.yaml`](curriculum.yaml)، [`templates/`](templates/)، فهارس المسارات الثمانية، وأتمتة التحقق ([`scripts/validate_repo.py`](scripts/validate_repo.py)) | ✅ مكتملة |
| **Phase 1** | محطة صفر كاملة (`00-station-zero/` — 10 وحدات تأسيسية مع دفاتر وأمثلة وواجبات) | ✅ مكتملة (10/10 وحدات) |
| **Phase 2** | المسار النموذجي الأول (`01-ai-engineering/` — 19 محطة + 4 مشاريع مستوى) | 🟡 المرحلة القادمة |
| **Phase 3** | مسارات التأسيس والبيانات (`02` تعلّم الآلة · `03` التعلّم العميق · `07` علم البيانات والتحليل) | 📋 مخططة |
| **Phase 4** | مسارات التوليد والرؤية (`04` اللغة والذكاء التوليدي · `05` الوكلاء الأذكياء · `06` الرؤية الحاسوبية) | 📋 مخططة |
| **Phase 5** | مسار الإنتاج والتشغيل (`08` النشر وعمليات التعلّم الآلي) | 📋 مخططة |
| **Phase 6** | التدقيق النهائي الشامل، توثيق الشهادات الـ 32، وتجهيز الإطلاق الرسمي | 📋 مخططة |

---

## الوثائق والملفات المرجعية

- [`START-HERE.md`](START-HERE.md) — دليل العضو الجديد: طريقة المذاكرة، تشغيل Colab، والواجبات والمشاريع.
- [`PROGRESS-TRACKER.md`](PROGRESS-TRACKER.md) — متتبع تقدم شخصي (10 وحدات + 159 محطة + 32 مشروعاً).
- [`CERTIFICATIONS.md`](CERTIFICATIONS.md) — دليل الشهادات الـ 32 المقترحة وحالة التحقق منها.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — دليل المساهمة للجنة والأعضاء ومعايير الجودة.
- [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) — ميثاق مجتمع المطورين.
- [`LICENSE`](LICENSE) — رخصة الاستخدام المفتوح (MIT للكود + CC-BY-SA 4.0 للمحتوى التعليمي).

<p align="center">
  <br />
  <img src="assets/sdc-logo-green.png" alt="المجتمع السعودي للمطورين" width="90" />
  <br />
  <sub>صُنع بعناية لمجتمع الذكاء الاصطناعي — المجتمع السعودي للمطورين (SDC)</sub>
</p>
