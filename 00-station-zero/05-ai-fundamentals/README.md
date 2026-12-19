[الوحدة السابقة: التوثيق والكتابة التقنية](../04-documentation-and-technical-writing/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: الذكاء الاصطناعي المسؤول والأمن](../06-responsible-ai-and-security/README.md)

# أساسيات الذكاء الاصطناعي وخريطة اختيار النهج الهندسي (`Rules` و`ML` و`DL` و`LLMs` والوكلاء)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/05-ai-fundamentals/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` مفاهيم التداخل ومصفوفة قرار 2026 + `30 د` تجربة الدفتر على 64 تذكرة ثنائية اللغة + `20 د` تحليل الإخفاق وتحدي `# TODO` + `20 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات لغة بايثون](../02-python/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rules_vs_ml_demo.py`](examples/rules_vs_ml_demo.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_ai_fundamentals_checkpoint.py`](tests/test_ai_fundamentals_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

أكثر قرار مكلف في مشاريع الذكاء الاصطناعي هو **اختيار تقنية أثقل مما تتطلبه المشكلة**: استدعاء نموذج لغوي كبير (`LLM`) لحساب ضريبة القيمة المضافة (`15%`) أو تصنيف تذاكر متكررة يحلها مصنّف خطي أو شجرة قرار (`LightGBM`) بتكلفة تقارب الصفر وزمن استجابة أقل من `2 ms`، أو بناء وكيل مستقل مفتوح الخطوات (`Open-Ended Agent`) لمهمة تنفّذها سلسلة خطوات حتمية (`Deterministic Workflow`) بثبات كامل.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تمييز علاقة الاحتواء المتداخلة بين `AI` و`Machine Learning` و`Deep Learning` و`Foundation Models / GenAI` ونماذج الاستدلال والوكلاء دون خلطها بسلسلة خطية مضللة.
- تشغيل مقارنة كمية عبر [`examples/rules_vs_ml_demo.py`](examples/rules_vs_ml_demo.py) على مجموعة من `64` تذكرة دعم وهندسة ثنائية اللغة (عربي/إنجليزي) بتقسيم طبقي (`Stratified Split`)، ومقارنة مصنّف القواعد الهشة بنموذج `TinyNaiveBayes` عبر `Precision` و`Recall` و`Macro-F1` ومصفوفة الالتباس.
- قياس حدود كل نهج عملياً: أين تتفوق القواعد الحتمية (`compute_saudi_vat`)، وأين يتفوق `TinyNaiveBayes` على القواعد، وأين يفرض ارتفاع نسبة الكلمات غير المرئية (`OOV Rate`) التصعيد إلى نموذج لغوي أو مراجعة بشرية.
- اجتياز جميع اختبارات [`tests/test_ai_fundamentals_checkpoint.py`](tests/test_ai_fundamentals_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

قاعدة 2026 الهندسية الذهبية: **ابدأ بأبسط نهج يحقق عتبة الدقة والموثوقية المطلوبة، ولا تصعد طبقة أعلى إلا بدليل رقمي من مجموعة تقييم حقيقية (`Hold-out Eval Set`)**:

| النهج المعماري | التوصية الافتراضية (2026) ومتى تختاره | التكلفة وزمن الاستجابة النموذجي | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **1. القواعد الحتمية (`Deterministic Rules / SQL / Regex`)** | **الافتراضي الأول** للعمليات المحاسبية والقانونية (`VAT 15%`، التحقق من صيغة `IBAN`، الصلاحيات، حدود التجاوز) | تكلفة صفرية تقريباً؛ أقل من `1 ms`؛ قابلية تدقيق `100%` | كتابة مئات شروط `if/else` لصياغات نصية حرة متغيرة يومياً |
| **2. تعلّم الآلة التقليدي (`Classical ML`: `Naive Bayes` / `LightGBM` / `CatBoost`)** | **الافتراضي** للبيانات الجدولية (`CSV`/`SQL`)، وتصنيف التذاكر المتكررة، والتنبؤ بالانقطاع أو الاحتيال (`Churn`/`Fraud`) | رخيص جداً على `CPU`؛ من `1 ms` إلى `15 ms` | استدعاء `LLM` مدفوع للتنبؤ برقم من جدول يحتوي `50,000` صف تاريخي |
| **3. التعلّم العميق التخصصي (`Specialized Deep Learning`)** | رؤية حاسوبية (`YOLO`/`ViT`)، تحويل صوت لنص (`Whisper`)، أو إشارات حسية عالية الأبعاد | متوسط (`GPU` للتدريب و`ONNX/GPU` للاستدلال) | تدريب شبكة عميقة من الصفر على جدول بيانات صغير (`< 5,000` صف) |
| **4. النماذج اللغوية + مسارات العمل الحتمية (`LLMs + Deterministic Workflows / RAG`)** | **الافتراضي لمهام اللغة الحرة:** التلخيص، الاستخراج المهيكَل (`Pydantic`)، والأسئلة المقيدة بمستندات (`Grounded RAG`) | أعلى تكلفة (`Tokens`)؛ `300 ms` إلى `3 s` (يُخفض عبر `Prompt Caching`) | الاعتماد على استدعاء حر بلا `Schema` ولا اختبارات انحدار ولا كبح للهلوسة |
| **5. نماذج الاستدلال والوكلاء (`Reasoning Models & Open-Ended Agents`)** | **فقط** للمهام متعددة الخطوات التي لا يمكن التنبؤ بمسارها مسبقاً (تصحيح كود معقد، بحث تحليلي متشعب بأدوات حقيقية) | الأعلى تكلفة وزمن استجابة (بسبب رموز التفكير المخفية وتكرار الاستدعاءات) | نشر وكيل مفتوح الحلقات بلا حد أقصى للخطوات ولا ميزانية رموز ولا صلاحيات دنيا |

> **متى لا تستخدم نماذج الاستدلال ولا الوكلاء المفتوحين (`Agents`) ولا حتى `ML`؟**
> لا تستخدم أي نموذج إحصائي (`ML` أو `LLM`) في قرار يملك قاعدة قانونية أو رياضية ثابتة بنسبة `100%`؛ لأن خطأً نسبته `0.5%` في حساب ضريبة أو فحص صلاحية يُعدّ خرقاً حرجاً. وبالمثل، لا تبنِ وكيلاً ذاتي التخطيط (`Autonomous Agent`) إذا أمكن تمثيل المهمة بخطوات ثابتة معروفة مسبقاً (`Router -> Retrieval -> Structured Extract -> Verify`)؛ فالمسارات الحتمية أرخص وأسرع وأسهل في الاختبار والمراقبة الإنتاجية.

---

## العلاقة المتداخلة بين مجالات الذكاء الاصطناعي (`Nested Sets`)

ليست هذه المفاهيم مراحل متتابعة في خط مستقيم، بل **مجموعات متداخلة (`Nested Hierarchy`)** حيث يحتوي كل مجال أوسع ما بداخله:

```mermaid
flowchart TB
    subgraph AI["Artificial Intelligence (AI) — الأنظمة القادرة على السلوك الذكي"]
        direction TB
        RULES["Symbolic & Deterministic Systems<br/>قواعد حتمية ومحركات بحث وتحقق منطقي"]
        subgraph ML["Machine Learning (ML) — التعلّم الإحصائي من البيانات"]
            direction TB
            CLASSICAL["Classical ML<br/>Naive Bayes · Logistic Regression · LightGBM / CatBoost"]
            subgraph DL["Deep Learning (DL) — الشبكات العصبية متعددة الطبقات"]
                direction TB
                PERC["Specialized Neural Models<br/>Vision (CNN/ViT) · Audio (ASR) · Embeddings"]
                subgraph GEN["Foundation Models & Generative AI (Transformers)"]
                    direction TB
                    LLM["LLMs & Deterministic Workflows<br/>Structured Outputs · Grounded RAG · Prompt Caching"]
                    AGENT["Reasoning Models & Agentic Systems<br/>Thinking Budgets · Multi-Step Tool Calling"]
                end
            end
        end
    end
```

### الأساس الرياضي المختصر لخط الأساس (`TinyNaiveBayes` ومقاييس التقييم)

يحسب المصنّف `TinyNaiveBayes` في [`examples/rules_vs_ml_demo.py`](examples/rules_vs_ml_demo.py) اللوغاريتم البعدي لكل فئة $c \in \mathcal{C}$ مع تنعيم لابلاس ($\alpha > 0$) لمنع الاحتمال الصفري عند ظهور كلمات جديدة:

$$\hat{y} = \arg\max_{c \in \mathcal{C}} \left( \log P(c) + \sum_{i=1}^{n} \log \frac{\text{count}(w_i, c) + \alpha}{\sum_{w \in V} \text{count}(w, c) + \alpha |V|} \right)$$

ولأن الدقة الإجمالية (`Accuracy`) وحدها قد تُخفي انهيار فئة معينة، نقيس كل فئة بثلاثة مؤشرات معيارية (`Precision` و`Recall` و$F_1$) ثم نحسب المتوسط غير الموزون (`Macro-F1`):

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## دورة حياة نظام الذكاء الاصطناعي وأعطاله الشائعة في الإنتاج

تمر أي خدمة ذكاء اصطناعي احترافية بست مراحل متصلة: **صياغة المشكلة ومقياس القرار (`Problem Framing`)**، ثم **بناء البيانات وخط الأساس البسيط (`Data & Baseline`)**، ثم **النمذجة أو هندسة السياق (`Modeling / Workflows`)**، ثم **التقييم الصارم على مجموعة معزولة (`Hold-out Eval`)**، ثم **النشر بحدود زمنية وأمنية (`Deployment`)**، وأخيراً **المراقبة المستمرة للانحراف (`Monitoring & Iteration`)**.

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. القفز إلى نموذج `LLM` أو وكيل قبل خط أساس (`Baseline`)** | فاتورة رموز مرتفعة وزمن استجابة يتجاوز `2 s` لمشكلة تصنيف بسيطة | غياب قياس مرجعي لقواعد أو `Classical ML` على نفس عينة الاختبار | ابنِ خط أساس (`Rules` ثم `TinyNaiveBayes` أو `LightGBM`) وقِس تحسن `Macro-F1` مقابل التكلفة قبل الترقية |
| **2. تسرب البيانات (`Data Leakage`)** | دقة `99%` في المختبر وانهيار مفاجئ إلى `65%` مع المستخدمين | خلط عينات الاختبار في التدريب أو احتساب إحصاءات التطبيع على كامل البيانات | افصل مجموعة الاختبار بالتقسيم الطبقي (`stratified_split`) منذ الدقيقة الأولى ولا تمسّها أثناء التطوير |
| **3. وهم الدقة (`Accuracy Paradox`)** | دقة `95%` بينما يفشل النظام في اكتشاف كل الحالات الحرجة | فئة نادرة تشكل `5%` فقط والنموذج يتوقع الفئة الغالبة دائماً | اعتمد `Precision` و`Recall` و`Macro-F1` ومصفوفة الالتباس (`Confusion Matrix`) كشرط قبول إلزامي |
| **4. فجوة المفردات وتغير اللغة (`OOV & Domain Drift`)** | انخفاض مفاجئ في جودة التصنيف مع مصطلحات جديدة أو لهجات لم تُرَ سابقاً | نموذج كيس كلمات (`Bag-of-Words`) لا يملك تمثيلاً دلالياً للكلمات غير المرئية | راقب `oov_rate` وعتبة الثقة (`predict_proba`) وصعّد التذاكر غير المألوفة إلى `Embeddings` أو `LLM` |
| **5. استخدام `ML` في منطق حتمي** | خطأ عشوائي في ضريبة `15%` أو رقم `IBAN` لعميل واحد من كل ألف | استبدال معادلة رياضية دقيقة بنموذج احتمالي | افصل القواعد المحاسبية والقانونية في دوال حتمية مختبرة (`compute_saudi_vat`) بعيداً عن النموذج |
| **6. حلقات الوكيل غير المنضبطة (`Runaway Agents`)** | استهلاك مئات الآلاف من الرموز أو استدعاءات متكررة بلا نتيجة | ترك وكيل مفتوح الخطوات بلا حد أقصى للتكرار ولا ميزانية استدلال | فضّل المسارات الحتمية (`Deterministic Workflows`) واضبط `max_steps` ومهلة زمنية صارمة للوكلاء |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لاستكشاف مجموعة تضم `64` تذكرة ثنائية اللغة، ومقارنة القواعد الهشة بنموذج `TinyNaiveBayes`، واختبار حساسية معامل التنعيم $\alpha$، ورصد عتبة التصعيد عند ارتفاع `oov_rate`، ثم إكمال تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rules_vs_ml_demo.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ai_fundamentals_checkpoint.py
```

### توزيع الوقت المقترح (90 دقيقة)

1. **المفاهيم ومصفوفة قرار 2026 (20 دقيقة):** استيعاب تداخل المجموعات (`AI > ML > DL > GenAI/Agents`)، والفرق بين المسارات الحتمية والوكلاء المفتوحين.
2. **التطبيق التفاعلي في الدفتر (30 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb)، وفحص التقسيم الطبقي (`48` تدريب / `16` اختبار)، وتحليل تفوق `TinyNaiveBayes` في `Macro-F1`.
3. **تحليل الإخفاق وإكمال تحدي `# TODO` (20 دقيقة):** اختبار قاعدة الضريبة الحتمية، وملاحظة فشل نموذج الكلمات عند ارتفاع `oov_rate`، وإكمال دالة التوجيه بثقة `route_ticket_with_confidence()`.
4. **بوابة إثبات البناء (20 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_ai_fundamentals_checkpoint.py`](tests/test_ai_fundamentals_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) — مدخل تطبيقي مفتوح يشرح الفرق بين البرمجة التقليدية وتعلّم الآلة ومقاييس التقييم.
- [Google — Introduction to ML Problem Framing](https://developers.google.com/machine-learning/problem-framing) — دليل صياغة المشكلة واختيار متى تحتاج تعلّم الآلة ومتى تكفي القواعد الحتمية.
- [Rules of Machine Learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد الهندسية الذهبية للبدء بخط أساس بسيط وبناء البنية التحتية قبل النماذج المعقدة.
- [Anthropic Engineering — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المرجع الهندسي العملي للمفاضلة بين المسارات الحتمية (`Workflows`) والوكلاء المفتوحين (`Agents`) في الإنتاج.
- [Elements of AI](https://www.elementsofai.com/) — مساق تأسيسي مفتوح يرسخ المفاهيم الأساسية وحدود الذكاء الاصطناعي والاحتمالات البايزية.

### شروحات فيديو مختارة (YouTube)
- [Hesham Asem — ما هو الذكاء الاصطناعي (الدورة الكاملة)](https://www.youtube.com/watch?v=knk-OkojGkk) *(عربي — تمهيد واضح لمفاهيم الذكاء الاصطناعي وتطوره وتطبيقاته)*.
- [Hesham Asem — ما هو علم تعلّم الآلة](https://www.youtube.com/watch?v=9-UTJxHXlVQ) *(عربي — توضيح الفرق الجوهري بين البرمجة التقليدية وتعلّم الآلة)*.
- [3Blue1Brown — But What Is a Neural Network? (Ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) *(EN — شرح بصري دقيق لحدس الشبكات العصبية العميقة)*.
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN — مدخل هندسي شامل لكيفية عمل النماذج اللغوية الكبيرة ومكانها ضمن منظومة AI)*.

[الوحدة السابقة: التوثيق والكتابة التقنية](../04-documentation-and-technical-writing/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: الذكاء الاصطناعي المسؤول والأمن](../06-responsible-ai-and-security/README.md)
