[⬅️ المحطة السابقة](../../level-3-advanced/15-robustness-and-dataset-bias/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-real-time-performance-profiling/README.md)

---

# المحطة 16 — `Edge inference and optimization` | الاستدلال على الأجهزة الطرفية والتحسين

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/16-edge-inference-and-optimization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتقدم — المحطات `11`–`15`](../../level-3-advanced/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/edge_conv_int8_optimizer.py`](examples/edge_conv_int8_optimizer.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تشغيل نماذج الرؤية الضخمة على كاميرا ذكية أو درون أو معالج طرفي (`Edge Device` مثل `Jetson` أو الهواتف) يصطدم مباشرة بحدود الذاكرة واستهلاك الطاقة وزمن الاستدلال!  
تعتمد هندسة الرؤية الطرفية على محورين متكاملين: **تصميم معماري خفيف عبر الالتفاف العمقي القابل للفصل (`Depthwise-Separable Convolution`)** الذي يقلص العمليات الحسابية (`MACs`) نحو `8×`، و**التكميم إلى `INT8`** لتقليص الذاكرة `4×` مع الحفاظ على الدقة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب فرق المعاملات والعمليات الحسابية (`MACs`) بين **`Standard Conv2D`** و**`Depthwise-Separable Conv2D`**.
2. تطبيق **التكميم المتماثل (`Symmetric INT8 Quantization`)** عبر معامل التحجيم `scale = max(|x|) / 127`.
3. محاكاة تنفيذ الالتفاف بأعداد صحيحة (`INT8 × INT8 -> INT32 Accumulator -> Dequantize`) وقياس خطأ التكميم `RMSE`.
4. التحقق من الحفاظ على تشابه `Cosine >= 0.999` مع توفير `4×` في حجم البيانات.

---

## 3. الشرح المفاهيمي والتقني المركز

### تحويل الالتفاف القياسي إلى معمارية طرفية مكمّمة

```mermaid
flowchart LR
    STD["Standard 3x3 Conv<br/>(K*K * Cin * Cout MACs)"] --> DW["Depthwise 3x3 + Pointwise 1x1<br/>(~8x Fewer MACs)"]
    DW --> Q["Symmetric INT8 Quantization<br/>scale = max(|x|) / 127"]
    Q --> INT["Integer MACs (4x Smaller Footprint)"]
    INT --> ERR["Check Cosine Sim >= 0.999 & RMSE"]
```

- **رياضيات الوفرة الحسابية:** نسبة تقليص العمليات في `Depthwise-Separable Conv` هي:
  $$\frac{1}{C_{\text{out}}} + \frac{1}{K^2}$$
  فمع نواة `3×3` و`128` قناة إخراج، تنخفض العمليات إلى نحو $\frac{1}{8.4}$ من التكلفة الأصلية!
- **تجميع `INT32`:** ضرب عددين من `INT8` ينتج قيماً تصل إلى `127 × 127`؛ وجمع `9` أو `25` ناتجاً يحتاج سجلاً أوسع (`INT32`) قبل إعادة التحجيم (`Dequantize`) لمنع الطفح.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره على الدقة والأداء | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تكميم موتر يحتوي قيماً شاذة متطرفة (`Outliers`) بمقياس واحد كامل | ضياع دقة القيم الصغيرة في خطوة تكميم واسعة جداً | استخدام **التكميم لكل قناة (`Per-Channel`)** أو قص القيم الشاذة (`Clipping Percentile`) |
| تكميم النموذج بعد التدريب (`PTQ`) بدون بيانات معايرة ممثلة | انحراف إحصائيات التفعيل وانهيار دقة الكشف على المشاهد الليلية | تمرير `100–500` عينة معايرة متنوعة أو استخدام التدريب الواعي بالتكميم (`QAT`) |
| استخدام تكميم `INT8` على عتاد لا يملك تسريعاً صحيحاً للأعداد الصحيحة | بطء إضافي بسبب التحويل المتكرر من `INT8` إلى `FP32` | قياس زمن الاستدلال الفعلي على الجهاز المستهدف (`Benchmark on Device`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — اختيار النماذج السريعة الخفيفة (`ConvNeXt-Tiny / MobileNet`) للبيئات المحدودة.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — فهم معماريات `MobileNet` و`Depthwise Separable Convolutions`.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تكميم النماذج وتصديرها للاستدلال الطرفي السريع.

### ب) مصادر إضافية مختارة
- [Howard et al. — MobileNets: Efficient CNNs for Mobile Vision](https://arxiv.org/abs/1704.04861) — الورقة المؤسسة للالتفاف العمقي القابل للفصل وتقليص `MACs`.
- [PyTorch Documentation — Quantization](https://pytorch.org/docs/stable/quantization.html) — المرجع الرسمي لأنماط التكميم (`Dynamic`، `Static PTQ`، `QAT`) في `PyTorch`.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *ضغط الشبكات البصرية وتكميمها للعمل على الأجهزة الطرفية.*
- [Standarity — What is Post-Training Quantization?](https://www.youtube.com/watch?v=vBJlhIxMO3Y) *(EN)* — *تقليل زمن الاستدلال وحجم النموذج عبر INT8.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب التطبيق التوفير الهندسي (`~8.4×` أقل في `MACs`) عند التحول إلى `Depthwise-Separable Conv`، ثم ينفّذ التفاف `3×3` على صورة `12×12` بصيغة `FP32` مقابل `INT8`، مثبتاً خفض الحجم `4×` مع تشابه `>= 0.999` و`RMSE < 0.02`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/edge_conv_int8_optimizer.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التكميم لكل قناة ومقارنة دقة `RMSE` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب نسبة تقليص العمليات في الالتفاف العمقي القابل للفصل رياضياً.
- [ ] تتبع خطوات التكميم المتماثل وإعادة التحجيم بعد الضرب الصحيح.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/edge_conv_int8_optimizer.py`](examples/edge_conv_int8_optimizer.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-robustness-and-dataset-bias/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-real-time-performance-profiling/README.md)
