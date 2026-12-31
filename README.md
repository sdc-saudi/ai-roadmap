<p align="center">
  <img src="assets/banner.svg" alt="SDC AI Roadmap — خريطة طريق الذكاء الاصطناعي" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Tracks-8-0B2E26?style=for-the-badge" alt="8 Tracks" />
  <img src="https://img.shields.io/badge/Stations-182-145A46?style=for-the-badge" alt="182 Stations" />
  <img src="https://img.shields.io/badge/Projects-32-B8F27C?style=for-the-badge&labelColor=0B2E26" alt="32 Projects" />
  <img src="https://img.shields.io/badge/Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab Ready" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--SA%204.0-2E7D32?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <strong><a href="https://sdc-saudi.github.io/ai-roadmap/">🌐 الموقع التفاعلي</a></strong> ·
  <strong><a href="START-HERE.md">🚀 ابدأ هنا</a></strong> ·
  <strong><a href="00-station-zero/README.md">🧭 محطة صفر</a></strong> ·
  <strong><a href="PROGRESS-TRACKER.md">✅ متتبع التقدم</a></strong> ·
  <strong><a href="CERTIFICATIONS.md">🎓 الشهادات</a></strong> ·
  <strong><a href="YOUTUBE-PLAYLISTS.md">🎥 فيديوهات YouTube</a></strong> ·
  <strong><a href="docs/SDC_AI_Roadmaps_WideRoad_Final.pdf">📄 نسخة PDF</a></strong> ·
  <strong><a href="CONTRIBUTING.md">🤝 المساهمة</a></strong>
</p>

---

# خريطة طريق الذكاء الاصطناعي — SDC AI Roadmap

> **«نتعلم مما نبني، ونبني مما نتعلم — Learn / Build / Share»**  
> المنهج التطبيقي المفتوح من **لجنة الذكاء الاصطناعي — المجتمع السعودي للمطورين (SDC)**؛ طريق متكامل يجمع في كل محطة **النبذة، الأهداف، الشرح المركّز، المصادر المنتقاة، دفتر Google Colab، الأمثلة العملية، والواجب التطبيقي الخفيف**.

---

## كيف تبدأ في 3 دقائق؟

اختر نقطة انطلاقك مباشرة بناءً على خلفيتك الحالية وهدفك:

| الخلفية أو الهدف الحالي | نقطة البداية المناسبة | المسار المقترح بعده |
| :--- | :--- | :--- |
| البدء من الأساسيات (Python أو Git أو مفاهيم الذكاء الاصطناعي) | [**محطة صفر (`00-station-zero`)**](00-station-zero/README.md) | ثم المسار `01` أو `02` أو `07` |
| بناء تطبيقات وخدمات ذكاء اصطناعي وأنظمة RAG | [**`01` هندسة الذكاء الاصطناعي**](tracks/01-ai-engineering/README.md) | ثم `04` أو `05` أو `08` |
| بناء النماذج التنبؤية وتحليل الأنماط وتعلّم الآلة | [**`02` تعلّم الآلة**](tracks/02-machine-learning/README.md) | ثم `03` أو `07` |
| التعمق في الشبكات العصبية العميقة وPyTorch | [**`03` التعلّم العميق**](tracks/03-deep-learning/README.md) | ثم `04` أو `06` |
| معالجة اللغة، النماذج اللغوية الكبيرة (LLMs)، والضبط الدقيق | [**`04` اللغة والذكاء التوليدي**](tracks/04-nlp-generative-ai/README.md) | ثم `01` أو `03` |
| تصميم الوكلاء الأذكياء (Agents) والأدوات وبروتوكول MCP | [**`05` الوكلاء الأذكياء**](tracks/05-agentic-ai/README.md) | ثم `01` أو `04` |
| معالجة الصور والفيديو واكتشاف الأجسام ونماذج VLMs | [**`06` الرؤية الحاسوبية**](tracks/06-computer-vision/README.md) | ثم `03` أو `04` |
| تحليل البيانات، لوحات المؤشرات، واختبارات A/B | [**`07` علم البيانات والتحليل**](tracks/07-data-science-analytics/README.md) | ثم `02` |
| نشر النماذج وتشغيلها في الإنتاج مع Docker وCI/CD ومراقبة | [**`08` النشر وعمليات التعلّم الآلي**](tracks/08-mlops-deployment/README.md) | مسار ختامي متكامل (أو التخصص في `01` / `05`) |

### خريطة اختيار المسار التفاعلية

```mermaid
flowchart TD
    START["تحديد نقطة الانطلاق"] --> Q1{"هل الأساسيات متقنة (Python + Git)؟"}
    Q1 -- "بحاجة لتأسيس أو مراجعة" --> SZ["🧭 محطة صفر (13 وحدة تأسيسية)"]
    Q1 -- "نعم" --> Q2{"ما التخصص المستهدف؟"}
    SZ --> Q2

    Q2 -- "تطبيقات LLM & RAG" --> T1["01 هندسة الذكاء الاصطناعي (21 محطة)"]
    Q2 -- "تعلّم الآلة والبيانات" --> T2["02 تعلّم الآلة (20 محطة)"]
    Q2 -- "تحليل البيانات وBI" --> T7["07 علم البيانات والتحليل (20 محطة)"]
    Q2 -- "الوكلاء الأذكياء وMCP" --> T5["05 الوكلاء الأذكياء (24 محطة)"]
    Q2 -- "النماذج اللغوية وLoRA" --> T4["04 اللغة والذكاء التوليدي (20 محطة)"]
    Q2 -- "الشبكات العصبية العميقة" --> T3["03 التعلّم العميق (22 محطة)"]
    Q2 -- "الصور والفيديو" --> T6["06 الرؤية الحاسوبية (21 محطة)"]
    Q2 -- "الإنتاج والنشر MLOps" --> T8["08 النشر وعمليات التعلّم الآلي (21 محطة)"]
```

> 👉 للحصول على خطة المذاكرة، طريقة تشغيل دفاتر Colab، وحل الواجبات والمشاريع: طالع [**دليل البدء (`START-HERE.md`)**](START-HERE.md).

---

## محطة صفر — الأساس المشترك (`00-station-zero`)

تضم **13 وحدة** تأسيسية مرتّبة من الأساس إلى ما يليه بحسب حاجة كل مسار:
- **6 وحدات إلزامية لجميع المسارات:** بيئات التطوير · Python · Git & GitHub · التوثيق والكتابة التقنية · أساسيات الذكاء الاصطناعي · الذكاء الاصطناعي المسؤول والأمن.
- **وحدة إلزامية لمسارات التطبيق:** APIs & JSON.
- **3 وحدات حسب الحاجة:** NumPy & Pandas · SQL & databases · Data visualization.
- **3 وحدات للأساس الرياضي للذكاء الاصطناعي:** الجبر الخطي للذكاء الاصطناعي · التفاضل والتدرجات والتحسين · الاحتمالات والإحصاء ونظرية المعلومات.

➡️ **[استكشف محطة صفر والتقييم السريع](00-station-zero/README.md)** *(متاحة بالكامل الآن — 13/13 وحدة)*

---

## جدول المسارات الثمانية

يتألف كل مسار من **4 مستويات** (*مبتدئ ← متوسط ← متقدم ← محترف*)، وينتهي كل مستوى بمشروع تطبيقي وشهادة مقترحة:

| # | المسار | Track | قبل البدء (Prerequisites) | المحطات | المشاريع | حالة المحتوى |
| :-: | :--- | :--- | :--- | :-: | :-: | :---: |
| **01** | [**هندسة الذكاء الاصطناعي**](tracks/01-ai-engineering/README.md) | AI Engineering | `Python + Git + APIs` | 21 | 4 | ✅ متاح |
| **02** | [**تعلّم الآلة**](tracks/02-machine-learning/README.md) | Machine Learning | `Python + NumPy & Pandas + Math Spine (11–13)` | 20 | 4 | ✅ متاح |
| **03** | [**التعلّم العميق**](tracks/03-deep-learning/README.md) | Deep Learning | `Python + Math Spine (11–13) + Machine Learning (Track 02)` | 22 | 4 | ✅ متاح |
| **04** | [**اللغة والذكاء التوليدي**](tracks/04-nlp-generative-ai/README.md) | NLP & Generative AI | `Python + Math Spine (11–13) + Deep Learning (Track 03)` | 20 | 4 | ✅ متاح |
| **05** | [**الوكلاء الأذكياء**](tracks/05-agentic-ai/README.md) | Agentic AI | `Python + APIs + AI Engineering (Track 01)` | 24 | 4 | ✅ متاح |
| **06** | [**الرؤية الحاسوبية**](tracks/06-computer-vision/README.md) | Computer Vision | `Python + Linear Algebra & Calculus (11–12) + Deep Learning (Track 03)` | 21 | 4 | ✅ متاح |
| **07** | [**علم البيانات والتحليل**](tracks/07-data-science-analytics/README.md) | Data Science & Analytics | `Python + SQL + NumPy/Viz + Probability & Stats (13)` | 20 | 4 | ✅ متاح |
| **08** | [**النشر وعمليات التعلّم الآلي**](tracks/08-mlops-deployment/README.md) | MLOps & AI Deployment | `Python + Git + Linux + APIs` | 21 | 4 | ✅ متاح |

---

## محتويات كل محطة تعليمية

تلتزم كل محطة داخل الخريطة بهيكل عملي واضح من 4 ركائز:

1. **نبذة، أهداف، وشرح مركّز (`README.md`):** عرض مباشر للمشكلة الهندسية، والمفاهيم الأساسية، وأبرز الأخطاء الشائعة في بيئة العمل، مع أزرار تنقل سريعة بين المحطات.
2. **مصادر تعليمية منتقاة:** تجمع بين الدورات المرجعية للخريطة ومصادر تقنية دقيقة مخصصة لموضوع المحطة.
3. **تطبيق تفاعلي + أمثلة (`notebook.ipynb` + `examples/`):** تشغيل فوري مجاني عبر **`Open in Colab`** إلى جانب ملفات كود نظيفة قابلة للتشغيل محلياً.
4. **واجب خفيف (`assignment.md`):** تمرين تطبيقي قصير (15–30 دقيقة) مع معايير نجاح واضحة وتحقق ذاتي قبل الانتقال.

---

## الوثائق والملفات المرجعية

- [`START-HERE.md`](START-HERE.md) — دليل البدء: أسلوب الدراسة، تشغيل Colab، وحل الواجبات والمشاريع.
- [`PROGRESS-TRACKER.md`](PROGRESS-TRACKER.md) — متتبع التقدم الشخصي (13 وحدة + 169 محطة + 32 مشروعاً = 214 وحدة تعليمية).
- [`CERTIFICATIONS.md`](CERTIFICATIONS.md) — دليل الشهادات المقترحة (32 شهادة) حسب المسار والمستوى.
- [`YOUTUBE-PLAYLISTS.md`](YOUTUBE-PLAYLISTS.md) — مكتبة الشروحات المرئية العربية والإنجليزية الموثّقة على YouTube.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — دليل المساهمة في إثراء المحتوى والأمثلة ومعايير الجودة.
- [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) — ميثاق مجتمع المطورين.
- [`LICENSE`](LICENSE) — رخصة الاستخدام المفتوح (MIT للكود + CC-BY-SA 4.0 للمحتوى التعليمي).

<p align="center">
  <br />
  <img src="assets/sdc-logo-green.png" alt="المجتمع السعودي للمطورين" width="90" />
  <br />
  <sub>المجتمع السعودي للمطورين (SDC) — لجنة الذكاء الاصطناعي</sub>
</p>
