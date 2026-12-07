[⬅️ المحطة السابقة](../14-fine-tuning-strategies/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-architecture-selection-and-benchmarking/README.md)

---

# المحطة 15 — `Debugging and interpretability` | تشخيص الأخطاء وقابلية التفسير العميقة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/15-debugging-and-interpretability/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — استراتيجيات الضبط الدقيق](../14-fine-tuning-strategies/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/dl_diagnostics_and_saliency.py`](examples/dl_diagnostics_and_saliency.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما تفشل شبكة عصبية عميقة في التعلّم، نادراً ما تُصدر رسالة خطأ برمجية؛ بل قد تتدرب بصمت بخسارة ثابتة أو دقة عشوائية!  
يتسلح مهندس التعلّم العميق **بمنهجية تشخيص مخبرية** تبدأ باختبار حفظ دفعة واحدة (`Overfit-One-Batch`) ورصد معايير التدرج (`Vanishing/Exploding`) ونسبة عصبونات `Dead ReLU`، ثم يستعمل **خرائط الأهمية التدرجية (`Saliency Maps`)** لكشف الميزات التي اعتمد عليها النموذج فعلاً.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق اختبار السلامة الأولي (`Overfit One Batch`) للتحقق من خلو المعمارية والانتشار العكسي من الأخطاء قبل تدريب مجموعة البيانات الكاملة.
2. بناء مراقب آلي لأمراض التدريب: تلاشي التدرجات (`< 1e-6`)، انفجار التدرجات (`> 50`)، قيم `NaN/Inf`، وموت عصبونات `ReLU`.
3. حساب خريطة الأهمية المعتمدة على التدرج (`Input Gradient Saliency = |dScore / dx|`) لتفسير قرارات النموذج.
4. كشف الاعتماد على ميزات مضللة (`Shortcut Learning / Spurious Correlations`) عبر تحليل الأهمية.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التشخيص المخبري للشبكات العصبية وقابلية التفسير

```mermaid
flowchart TD
    SAN["1. Overfit One Batch Sanity Check"] --> FAIL{"Loss Drops to ~0?"}
    FAIL -- "No" --> BUG["Inspect LR, Loss Wiring, Labels, Grads"]
    FAIL -- "Yes" --> MON["2. Full Run Telemetry Monitor"]
    MON --> PATH{"Pathology Check:<br/>NaN · Dead ReLU · Grad Norms"}
    PATH --> SAL["3. Input-Gradient Saliency |dScore/dx|<br/>Verify Model Focuses on True Features"]
```

- **معجزة اختبار الدفعة الواحدة:** إذا عجزت الشبكة عن حفظ `8` أمثلة فقط والوصول بخسارتها إلى الصفر تقريباً، فلا فائدة إطلاقاً من تشغيلها على مليون عينة أو تعديل `Dropout`؛ فالمشكلة قطعاً في التوصيل أو التدرجات أو التطبيع.
- **تفسير القرارات يكشف الاختصارات:** أظهرت تجارب واقعية نماذج طبية تصنف صور الأشعة بدقة عالية، لكن خرائط `Saliency` كشفت أنها تنظر إلى علامة المستشفى في زاوية الصورة لا إلى الورم!

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل تجربة لمدة `10` ساعات على كامل البيانات قبل اختبار حفظ دفعة واحدة | هدر الحوسبة والوقت في تدريب نموذج يحوي خطأ في خسارة أو أبعاد | بدء أي تجربة جديدة باختبار `Overfit One Batch` خلال ثوانٍ |
| اعتماد معدل تعلّم مفرط مع `ReLU` دون مراقبة نسبة التصفير | موت معظم عصبونات `ReLU` بحيث تبقى مخرجاتها صفراً وتندثر تدرجاتها للأبد | مراقبة نسبة `Dead ReLU` واستخدام `GELU/LeakyReLU` أو `Warmup` عند ارتفاعها |
| الاكتفاء بدقة التحقق الإجمالية دون فحص ما يركز عليه النموذج | انهيار النموذج عند النشر في بيئة جديدة تغيب فيها الميزات المضللة | توليد خرائط `Saliency` أو مقارنة أوزان الانتباه لعينات ناجحة وفاشلة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Andrej Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — المرجع الكلاسيكي لمنهجية الفحص التدريجي وتشخيص أمراض التدريب خطوة بخطوة.
- [Captum — Model Interpretability for PyTorch](https://captum.ai/docs/introduction) — مكتبة وتوثيق أدوات التفسير وخرائط الأهمية والتدرجات المتكاملة في `PyTorch`.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — How Might LLMs Store Facts (Ch. 7)](https://www.youtube.com/watch?v=9-Jl0dxWQs8) *(EN)* — *تفسير سلوك الطبقات وكيف تخزن الشبكات المعلومات.*
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN)* — *تتبع تلاشي وانفجار التدرجات وتشخيص الشبكة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مدقق صحة التدريب `audit_training_health` الذي يلتقط تلاشي وانفجار التدرج ونسبة `Dead ReLU`، ثم يحسب خريطة الأهمية `input_gradient_saliency` لكشف الميزة المهيمنة على القرار.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/dl_diagnostics_and_saliency.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تشخيص الأخطاء وقابلية التفسير العميقة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] سرد خطوات الفحص المنهجي عند ثبات الخسارة وعدم تعلّم النموذج.
- [ ] تفسير دلالة القيمة المطلقة للمشتقة `|dScore / dx_j|` في تحديد حساسية التنبؤ لكل ميزة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/dl_diagnostics_and_saliency.py`](examples/dl_diagnostics_and_saliency.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لمشروع المستوى عبر [مشروع المستوى المتقدم](../project-fine-tune-benchmark-advanced-model/README.md).

---

[⬅️ المحطة السابقة](../14-fine-tuning-strategies/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-architecture-selection-and-benchmarking/README.md)
