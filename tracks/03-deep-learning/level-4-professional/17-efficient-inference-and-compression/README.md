[⬅️ المحطة السابقة](../16-architecture-selection-and-benchmarking/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-training-at-scale/README.md)

---

# المحطة 17 — `Efficient inference and compression` | الاستدلال الفعّال وضغط النماذج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/17-efficient-inference-and-compression/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — اختيار المعمارية والقياس المعياري](../16-architecture-selection-and-benchmarking/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/quantization_and_pruning.py`](examples/quantization_and_pruning.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

نشر النماذج العميقة بتكلفة وزمن استجابة مقبولين يتطلب إتقان تقنيات **الاستدلال الفعّال وضغط النماذج (`Model Compression & Efficient Inference`)**.  
تشمل هذه التقنيات تقليص عرض الأوزان عبر **التكميم المتماثل إلى `INT8`** (توفير `4×` من الذاكرة مقارنة بصيغة `FP32`)، إزالة الأوزان الضعيفة عبر **التقليم (`Magnitude Pruning`)**، وضبط استهلاك الذاكرة أثناء توليد النصوص الطويلة بتقليص حجم **`KV-Cache`** عبر آليات مثل `Grouped-Query Attention (GQA)`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ التكميم المتماثل بعد التدريب (`Symmetric INT8 PTQ`) وحساب معامل التحجيم `scale = max(|W|) / 127` وخطأ فك التكميم.
2. تطبيق التقليم حسب المقدار (`Magnitude Pruning`) عبر نسب تشتت متزايدة (`30%`، `50%`، `80%`) ورصد منحنى تدهور الخرج.
3. حساب استهلاك ذاكرة `KV-Cache` بالغيغابايت ومقارنة `Multi-Head Attention (MHA)` مع `Grouped-Query Attention (GQA)`.
4. التمييز بين التكميم بعد التدريب (`PTQ`) والتكميم أثناء التدريب (`QAT`) ومتى يلزم استخدام كل منهما.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط ضغط النموذج وتقليل بصمة الذاكرة وقت الاستدلال

```mermaid
flowchart LR
    FP32["FP32 Weights (4 Bytes/param)"] --> PTQ["Symmetric INT8 Quantization<br/>scale = max|W| / 127 (4x Smaller)"]
    FP32 --> PRN["Magnitude Pruning<br/>Zero Out |w| < threshold"]
    PTQ --> EVAL["Measure Output RMSE & Accuracy Drop"]
    PRN --> EVAL
    EVAL --> KV["Optimize KV-Cache (MHA -> GQA)<br/>Scale Long-Context Batch Serving"]
```

- **خطر القيم الشاذة (`Outliers`) في التكميم:** وجود وزن واحد متطرف بقيمة عالية جداً في الموتر يضخم `scale = max(|W|)/127` فتتكدس بقية الأوزان العادية في قيم قليلة؛ ولذا يُستخدم **التكميم لكل قناة (`Per-Channel Quantization`)** لتقليل الخطأ بشدة.
- **لماذا يهيمن `KV-Cache` على ذاكرة التوليد؟** لأن النموذج يحفظ متجهات `Key` و`Value` لكل طبقة ولكل رمز سابق ولكل طلب في الدفعة، فخفض رؤوس المفتاح والقيمة عبر `GQA` يضاعف سعة الدفعة المتزامنة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تطبيق تكميم `Per-Tensor` بمقياس واحد على مصفوفة تحوي قناة ذات قيم متطرفة | تدهور حاد في الدقة رغم صغر نسبة القيم الشاذة | الانتقال إلى التكميم لكل قناة (`Per-Channel`) أو اعتماد `QAT` |
| افتراض أن التقليم غير المهيكَل (`Unstructured Sparsity 50%`) يسرّع الاستدلال تلقائياً على أي عتاد | لا تتسارع العمليات إذا لم يدعم العتاد ضرب المصفوفات المتناثرة (`2:4 Structured Sparsity`) | اختيار تقليم مهيكل (`Channel / 2:4 Pruning`) إذا كان الهدف تسريع الزمن وليس التخزين فقط |
| تجاهل نمو `KV-Cache` عند رفع حد `max_seq_len` أو `batch_size` | نفاد الذاكرة أثناء التشغيل الفعلي مع الطلبات الطويلة | حساب ميزانية `KV-Cache` مسبقاً وتطبيق `GQA` أو `PagedAttention` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Documentation — Quantization](https://pytorch.org/docs/stable/quantization.html) — المرجع الرسمي لأساليب `PTQ` الديناميكي والثابت و`QAT` في `PyTorch`.
- [PyTorch Tutorials — Pruning Tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html) — دليل عملي لتقليم الأوزان ومقارنة التشتت المحلّي والعالمي.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *كيف يقلص التكميم حجم الشبكة ويسرّع الاستدلال.*
- [Standarity — What is Post-Training Quantization?](https://www.youtube.com/watch?v=vBJlhIxMO3Y) *(EN)* — *التكميم بعد التدريب PTQ وقياس أثره على الدقة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ الكود تكميم `INT8` المتماثل ويقيس `RMSE` للخرج المصفوفي أمام المرجع، ثم يقارن نسب التقليم `30%` و`50%` و`80%`، ويختتم بحساب ذاكرة `KV-Cache` موضحاً توفير `GQA` بمقدار `4×`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/quantization_and_pruning.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — الاستدلال الفعّال وضغط النماذج (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] كتابة معادلتي التكميم `round(w / scale)` وفك التكميم `q * scale` وتأثيرهما على الذاكرة.
- [ ] بيان سبب ازدياد `Output RMSE` مع رفع نسبة التقليم دون إعادة ضبط.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/quantization_and_pruning.py`](examples/quantization_and_pruning.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-architecture-selection-and-benchmarking/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-training-at-scale/README.md)
