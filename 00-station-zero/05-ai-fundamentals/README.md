[⬅️ الوحدة السابقة](../04-documentation-and-technical-writing/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../06-responsible-ai-and-security/README.md)

---

# الوحدة 05 — `AI fundamentals` | أساسيات الذكاء الاصطناعي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/05-ai-fundamentals/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | إلزامية لجميع المسارات (`Mandatory`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) + [`examples/rules_vs_ml_demo.py`](examples/rules_vs_ml_demo.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

كثير من المشاريع تتعثر قبل أن تبدأ بسبب استخدام تقنية ضخمة لمشكلة لا تحتاجها — مثل استدعاء نموذج لغوي مكلف لمهمة تحلّها قاعدة بسيطة أو شجرة قرار (`Decision Tree`).  
يوفّر الفهم الواضح للفرق بين **AI** و**Machine Learning** و**Deep Learning** و**Generative AI**، إلى جانب فهم **دورة حياة النظام (AI Lifecycle)** وقيود كل نهج، بوصلة معمارية دقيقة قبل الانطلاق في أي مسار تخصصي.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. التمييز بدقة بين `Artificial Intelligence` و`Machine Learning` و`Deep Learning` و`Generative AI`.
2. اختيار النهج الأنسب للمشكلة (قواعد ثابتة vs ML تقليدي vs تعلم عميق vs نماذج لغوية LLMs).
3. شرح المراحل الست لدورة حياة نظام الذكاء الاصطناعي من صياغة المشكلة حتى المراقبة الإنتاجية.
4. تشخيص القيود الجوهرية للنماذج (تغير توزيع البيانات `Data Drift`، الهلوسة `Hallucination`، وتكلفة التشغيل وزمن الاستجابة).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) العلاقة المتداخلة بين المفاهيم الأربعة

```mermaid
flowchart TB
    AI["Artificial Intelligence (AI)<br/>أي نظام يظهر سلوكاً ذكياً (يشمل القواعد الثابتة والبحث)"]
    ML["Machine Learning (ML)<br/>أنظمة تتعلّم الأنماط من البيانات بدل برمجة القواعد يدوياً"]
    DL["Deep Learning (DL)<br/>شبكات عصبية متعددة الطبقات للصور والصوت والنصوص"]
    GEN["Generative AI & LLMs<br/>نماذج تولّد نصوصاً أو صوراً أو كوداً وتعتمد على Transformers"]
    AI --> ML --> DL --> GEN
```

### ب) متى تستخدم كل تقنية؟ (جدول القرار الهندسي)

| النهج | متى يكون هو الخيار الأفضل؟ | متى تتجنبه؟ |
| :--- | :--- | :--- |
| **قواعد ثابتة (`Rule-Based`)** | شروط قانونية/محاسبية صارمة بنسبة 100% ومحدودة العدد | النصوص المتنوعة أو الأنماط غير الخطية |
| **تعلّم الآلة (`Classical ML`)** | بيانات جدولية (`CSV/SQL`)، تصنيف تذاكر، تنبؤ أرقام، ميزانية صغيرة | الصور الخام أو الفيديو أو توليد نصوص حرة |
| **التعلّم العميق (`Deep Learning`)** | صور، فيديو، صوت، أو بيانات غير مهيكلة ضخمة | بيانات جدولية صغيرة (< 5,000 صف) حيث تتفوق الأشجار |
| **الذكاء التوليدي (`LLMs / GenAI`)** | تلخيص، استخراج من نصوص معقدة، محادثة طبيعية، بحث دلالي (`RAG`) | حسابات رقمية بحتة أو قرارات حتمية بتكلفة وزمن استجابة حرجين |

### ج) دورة حياة نظام الذكاء الاصطناعي (6 مراحل)
1. **صياغة المشكلة (`Problem Framing`):** ما القرار التجاري ومقياس النجاح؟
2. **البيانات وخط الأساس (`Data & Baseline`):** جمع وتنظيف البيانات وبناء أبسط نموذج مرجعي.
3. **التدريب / تصميم النظام (`Modeling / Prompting`):** تدريب النموذج أو هندسة خط الاسترجاع.
4. **التقييم الصارم (`Evaluation`):** اختبار على بيانات لم يرها النظام (`Hold-out Test Set`).
5. **النشر (`Deployment`):** تقديمه عبر API مع حدود زمنية وأمنية.
6. **المراقبة والتحديث (`Monitoring & Iteration`):** رصد الانحراف والأخطاء وإعادة الضبط.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | البديل الهندسي الصحيح |
| :--- | :--- | :--- |
| البدء بأعقد نموذج (LLM/DL) قبل اختبار Baseline بسيط | تكلفة عالية وزمن تطوير طويل دون إثبات القيمة | ابدأ بقاعدة أو نموذج خطي بسيط كخط أساس تقيس فوقه التحسن |
| خلط دقة التدريب بدقة الواقع (`Overfitting`) | أداء مبهر في المعمل وانهيار تام مع المستخدمين | افصل مجموعة الاختبار تماماً ولا تتخذ قرارات الضبط عليها |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft Learn — Get Started with AI Apps & Agents](https://learn.microsoft.com/en-us/training/paths/get-started-ai-apps-agents/) — مسار مفتوح ومحدّث لأساسيات تطبيقات الذكاء الاصطناعي ودورة حياة الأنظمة.
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) — مدخل تطبيقي مفتوح يوضح الفروق العملية بين البرمجة التقليدية وتعلّم الآلة.

### ب) مصادر إضافية مختارة
- [Elements of AI](https://www.elementsofai.com/) — مساق تأسيس مفاهيمي مجاني يشرح حدود الذكاء الاصطناعي ومفاهيمه بدقة.
- [Rules of Machine Learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml) — قواعد ذهبية لبناء أنظمة ML من خط الأساس الأول.



### ج) شروحات فيديو مختارة (YouTube)
- [Hesham Asem — ما هو الذكاء الاصطناعي (الدورة الكاملة)](https://www.youtube.com/watch?v=knk-OkojGkk) *(عربي)* — *تمهيد عربي مبسط لمفهوم الذكاء الاصطناعي وتطوره وتطبيقاته.*
- [Hesham Asem — ما هو علم تعلّم الآلة](https://www.youtube.com/watch?v=9-UTJxHXlVQ) *(عربي)* — *توضيح الفرق الجوهري بين البرمجة التقليدية وتعلّم الآلة.*
- [3Blue1Brown — But What Is a Neural Network? (Ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) *(EN)* — *شرح بصري لحدس عمل الشبكات العصبية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

في هذا التطبيق نبني **مقارنة حية بدون أي مكتبات خارجية** بين:
1. مصنّف يعتمد على **القواعد والكلمات المفتاحية (`Rule-based`)**.
2. مصنّف تعلّم آلي بسيط (`Naive Word-Frequency ML`) يتعلّم الأوزان تلقائياً من أمثلة التدريب.

شغّل الدفتر عبر **`Open in Colab`** أو نفّذ السكربت محلياً:

```bash
python3 examples/rules_vs_ml_demo.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

طبّق تصنيف سيناريوهات الواقع ووسّع أمثلة المقارنة في 20 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز الواضح بين AI وML وDL وGenAI وحدود كل منها.
- [ ] فهم أهمية البدء بخط أساس (`Baseline`) بسيط قبل النماذج المعقدة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rules_vs_ml_demo.py`](examples/rules_vs_ml_demo.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../04-documentation-and-technical-writing/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../06-responsible-ai-and-security/README.md)
