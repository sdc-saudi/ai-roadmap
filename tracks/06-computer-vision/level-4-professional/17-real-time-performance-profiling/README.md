[⬅️ المحطة السابقة](../16-edge-inference-and-optimization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-video-pipeline-deployment/README.md)

---

# المحطة 17 — `Real-time performance profiling` | قياس وتحليل الأداء في الوقت الحقيقي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/17-real-time-performance-profiling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — الاستدلال على الأجهزة الطرفية والتحسين](../16-edge-inference-and-optimization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_latency_profiler.py`](examples/vision_latency_profiler.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في أنظمة الرؤية الفورية (`30 FPS` أي ميزانية **`33.33 ms` لكل إطار**)، لا يكفي تحسين سرعة الشبكة العصبية وحدها؛ لأن فك تشفير الصورة وتغيير حجمها (`Preprocess`) أو خوارزمية `NMS` في النهاية (`Postprocess`) قد يلتهم نصف الميزانية الزمنية!  
يعلّمنا **تحليل الأداء المرحلي (`Stage Profiling`)** تفكيك زمن كل إطار عبر مراحله الثلاث، ومراقبة **`p50` و`p95`** بدلاً من المتوسط وحده لاكتشاف قمم التأخير (`Tail Spikes`) وتطبيق التحسين في موضع الاختناق الفعلي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. قياس أزمنة المراحل الثلاث لكل إطار: `Preprocess` (تجهيز) و`Infer` (الاستدلال) و`Postprocess` (الفرز و`NMS`).
2. حساب المئويات الإحصائية **`p50` و`p95`** ومعدل الإطارات الفعلي (`FPS`) وميزانية سقوط الإطارات (`Drop Budget`).
3. تحديد **عنصر الاختناق (`Bottleneck Stage`)** برمجياً وتوجيه التحسين إليه (`2.2x` تسريع بالانتقال إلى `INT8`).
4. فحص الامتثال لاتفاقية مستوى الخدمة (`SLO: p95 <= 33.33 ms` و`drop_rate <= 5%`).

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة التنميط والتحقق من ميزانية الوقت الحقيقي

```mermaid
flowchart LR
    FR["Frame Stream (50 Frames)"] --> ST["Measure 3 Stages<br/>Preprocess · Infer · Postprocess"]
    ST --> PCT["Compute p50 / p95 & FPS"]
    PCT --> BTL["Identify Bottleneck Stage"]
    BTL --> SLO{"p95 <= 33.33ms<br/>& Drop <= 5%?"}
    SLO -- "No" --> VIO["SLO_VIOLATION -> Optimize Bottleneck"]
    SLO -- "Yes" --> OK["PASS (Real-Time 30+ FPS)"]
```

- **قانون أمدال (`Amdahl's Law`) في خطوط الرؤية:** إذا كانت مرحلة `Infer` تستهلك `75%` من الزمن، فتسريعها `2.2×` يحوّل المنظومة من `SLO_VIOLATION` (`26 FPS`) إلى `PASS` (`45+ FPS`)؛ بينما تسريع `Postprocess` الذي لا يستهلك سوى `9%` لن ينقذ اتفاقية مستوى الخدمة (`SLO`).
- **لماذا `p95` أخطر من المتوسط في الفيديو؟** قد يبلغ متوسط زمن الإطار `28 ms` لكن القفزات الدورية (`39 ms`) تسبب تقطيعاً ملحوظاً في البث المباشر؛ و`p95` يفضحها فوراً.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأداء | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تحسين كود الاستدلال بينما عنق الزجاجة في فك ضغط الصور أو تغيير حجمها على المعالج المركزي (`CPU`) | بقاء معدل الإطارات منخفضاً رغم تسريع المعالج الرسومي (`GPU`) | قياس كل مرحلة على حدة قبل اختيار أي تعديل |
| الاعتماد على متوسط زمن الإطارات لإعلان الجاهزية الفورية | حدوث تجمدات دورية وتجاوز ميزانية `33.3 ms` في `10%` من الوقت | اشتراط تحقيق **`p95 <= 33.33 ms`** ومراقبة `drop_rate` |
| تضمين خطوات تسخين البطاقة الرسومية (`Warmup`) في إحصائيات القياس | تشويه `p95` بقمم التهيئة الأولية للكاش والذاكرة | استبعاد أول `5–10` إطارات تسخين (`Warmup`) قبل بدء التنميط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — موازنة حجم الدخل والمعمارية مع زمن الاستجابة المستهدف.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — تحليل تكاليف العمليات في الشبكات العصبية البصرية.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — استخدام مؤقّتات القياس الدقيقة وفحص مراحل التشغيل.

### ب) مصادر إضافية مختارة
- [PyTorch Profiler Recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — الدليل الرسمي لتنميط مراحل المعالج المركزي (`CPU`) والمعالج الرسومي (`GPU`) واكتشاف الاختناقات.
- [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html) — ممارسات قياس الأداء وضبط الكمون في الوقت الحقيقي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *قياس معدلات الإطارات وتحديد عنق الزجاجة في المعالجة الفورية.*
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *تسريع المراحل الثقيلة لتحقيق استدلال زمني مستقر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محلّلاً مرحلياً يقيس `50` إطاراً ويقارن خط الأساس (`FP32` حيث يخرق `p95` حد `33.33 ms` وتنطلق حالة `SLO_VIOLATION`) مع خط `INT8` المحسّن (`2.2×` تسريع لمرحلة `infer`) الذي يجتاز حدود `SLO` بمعدل يفوق `45 FPS`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vision_latency_profiler.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب حصص المراحل وتحسين عنق الزجاجة لتحقيق 60 FPS (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب `p50` و`p95` يدوياً وفهم دلالة كل منهما في تدفق الفيديو.
- [ ] اكتشاف عنق الزجاجة الفعلي قبل استثمار الجهد الهندسي في التحسين.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vision_latency_profiler.py`](examples/vision_latency_profiler.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-edge-inference-and-optimization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-video-pipeline-deployment/README.md)
