[⬅️ المحطة السابقة](../../level-1-beginner/05-training-loops/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-cnn-architectures/README.md)

---

# المحطة 06 — `Regularization and normalization` | التنظيم والتطبيع (Regularization & Normalization)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/06-regularization-and-normalization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المبتدئ — المحطات `01`–`05`](../../level-1-beginner/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reg_and_norm_lab.py`](examples/reg_and_norm_lab.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما تزداد سعة الشبكة العصبية يصبح حفظ بيانات التدريب مع الضوضاء (`Overfitting`) خطراً حقيقياً، كما تتذبذب توزيعات التفعيلات الداخلية بين الطبقات العميقة.  
تعالج تقنيات **التنظيم (`L2 Weight Decay`، `Dropout`)** فجوة التعميم بين التدريب والاختبار، بينما يثبّت **التطبيع (`BatchNorm`، `LayerNorm`)** مقياس التفعيلات مما يسمح بمعدلات تعلّم أعلى واستقرار أسرع.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ `Inverted Dropout` مع التحجيم `1 / (1 - p)` في التدريب وإيقافه تماماً في التقييم.
2. التمييز الدقيق بين `BatchNorm` (تطبيع عبر الدفعة + متوسطات جارية) و`LayerNorm` (تطبيع عبر ميزات العينة الواحدة).
3. قياس أثر معامل التنظيم `L2 Weight Decay` في تقليص معيار الأوزان وخفض خطأ التحقق.
4. اختيار طبقة التطبيع المناسبة حسب المعمارية: `BatchNorm` للرؤية والدفعات الكبيرة مقابل `LayerNorm` للمحولات والتسلسلات.

---

## 3. الشرح المفاهيمي والتقني المركز

### الفرق البنيوي بين BatchNorm وLayerNorm ومسار Inverted Dropout

```mermaid
flowchart LR
    ACT["Hidden Activations"] --> NORM{"Normalization Type"}
    NORM -- "BatchNorm (CNNs)" --> BN["Mean/Var across Batch<br/>+ Running Stats for Eval"]
    NORM -- "LayerNorm (Transformers)" --> LN["Mean/Var across Features<br/>Independent of Batch Size"]
    BN --> DR{"Training Mode?"}
    LN --> DR
    DR -- "Yes" --> ID["Inverted Dropout<br/>Mask & Scale by 1/(1-p)"]
    DR -- "No (Eval)" --> PASS["Pass Unchanged"]
```

- **لماذا `Inverted Dropout`؟** لأن قسمة التفعيلات النشطة على `(1 - p)` وقت التدريب تحفظ القيمة المتوقعة للخرج ثابتة، فيصبح مسار الاستدلال (`Inference`) نظيفاً بلا أي عمليات ضرب إضافية.
- **متى يتعثر `BatchNorm`؟** عندما يكون حجم الدفعة صغيراً جداً (`Batch Size <= 4`) أو تختلف أطوال التسلسلات؛ وهنا يتفوق `LayerNorm` أو `GroupNorm`.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترك `Dropout` مفعلاً أو `BatchNorm` في وضع التحديث أثناء التقييم | تذبذب عشوائي في التنبؤات أو تدهور حاد في الدقة عند الاستدلال | الالتزام الصارم بوضع `training=False` (`model.eval()`) قبل أي اختبار أو نشر |
| تطبيق `Weight Decay` على معاملات التحجيم والانحياز في `BatchNorm/LayerNorm` | تقييد غير مبرر لقدرة طبقة التطبيع على استعادة النطاق الأمثل | استثناء أوزان `Bias` و`Norm gamma/beta` من مجموعات معاملات `Weight Decay` |
| اعتماد `BatchNorm` على دفعات بحجم `1` أو `2` | تقدير مشوّه جداً للتباين يؤدي لتدهور التدريب | التحول إلى `LayerNorm` أو `GroupNorm` أو زيادة الدفعة عبر التراكم |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Ioffe & Szegedy — Batch Normalization Paper](https://arxiv.org/abs/1502.03167) — الورقة المؤسسة لتطبيع الدفعات وأثره في تسريع تدريب الشبكات العميقة.
- [Ba, Kiros & Hinton — Layer Normalization Paper](https://arxiv.org/abs/1607.06450) — عرض تطبيع الطبقة واستقلاليته التامة عن حجم الدفعة.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Regularization: Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30) *(EN)* — *تنظيم الأوزان L2 لتقليل التخصيص الزائد وتحسين التعميم.*
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN)* — *تطبيق Dropout وBatchNorm وLayerNorm داخل الشبكات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يتحقق المثال من ثبات القيمة المتوقعة في `Inverted Dropout` عند `p=0.25`، ويقارن إحصائيات `BatchNorm1D` مع `LayerNorm`، كما يوضح كيف يخفض `L2 Weight Decay` خطأ التحقق عندما تحتوي البيانات على ميزات ضوضائية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/reg_and_norm_lab.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التنظيم والتطبيع (Regularization & Normalization) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] شرح دور المتوسطات الجارية (`running_mean`، `running_var`) في `BatchNorm` أثناء التقييم.
- [ ] بيان سبب استخدام `LayerNorm` في المحولات (`Transformers`) بدلاً من `BatchNorm`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/reg_and_norm_lab.py`](examples/reg_and_norm_lab.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-training-loops/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-cnn-architectures/README.md)
