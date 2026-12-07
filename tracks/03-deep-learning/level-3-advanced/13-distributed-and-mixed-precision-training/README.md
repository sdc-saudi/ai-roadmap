[⬅️ المحطة السابقة](../12-representation-and-contrastive-learning/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-fine-tuning-strategies/README.md)

---

# المحطة 13 — `Distributed and mixed precision training` | التدريب الموزع والدقة المختلطة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/13-distributed-and-mixed-precision-training/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mixed_precision_ddp_sim.py`](examples/mixed_precision_ddp_sim.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يتجاوز حجم النموذج والدفعات قدرات بطاقة رسوميات واحدة بالدقة الكاملة (`FP32`)، يصبح **التدريب بالدقة المختلطة (`Automatic Mixed Precision`)** و**التدريب الموزع (`DDP`)** أداتين أساسيتين لمضاعفة السرعة وتوفير نصف الذاكرة.  
تكمن البراعة الهندسية في معرفة حدود النطاق العددي بين `FP16` (يحتاج `Dynamic GradScaler` لمنع تلاشي التدرجات الصغيرة) و`BF16` (يحافظ على مجال الأس العشري لصيغة `FP32`)، مع مطابقة حسابات **تراكم التدرجات (`Gradient Accumulation`)** ومزامنة `AllReduce`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز الدقيق بين تمثيلات الأرقام العشرية `FP32` و`FP16` و`BF16` وخطر `Underflow` و`Overflow`.
2. فهم آلية عمل `Dynamic GradScaler` (الضرب في عامل تحجيم، كشف `Inf/NaN`، والتراجع التلقائي `Backoff`).
3. تحقيق التكافؤ الرياضي للدفعة الكبيرة عبر تراكم التدرجات (`Gradient Accumulation`) على دفعات مجهرية مع القسمة على `accum_steps`.
4. محاكاة مزامنة متوسط التدرجات عبر البطاقات في نمط **البيانات الموزعة المتوازية (`DDP AllReduce`)**.

---

## 3. الشرح المفاهيمي والتقني المركز

### تدفق الدقة المختلطة مع GradScaler وتكافؤ التراكم ومزامنة DDP

```mermaid
flowchart LR
    MB["Micro-Batch Forward (FP16 / BF16)"] --> LOSS["Loss * Scale (GradScaler)"]
    LOSS --> BW["Backward + Accumulate / K"]
    BW --> SYNC["DDP AllReduce Mean across GPUs"]
    SYNC --> UNSC["Unscale Grads (/ Scale)"]
    UNSC --> CHK{"Inf or NaN?"}
    CHK -- "Yes" --> SKIP["Skip Optimizer Step & Halve Scale"]
    CHK -- "No" --> OPT["Apply FP32 Master Weight Update"]
```

- **أفضلية `BF16` على العتاد الحديث:** يخصص `BFloat16` `8` بتات للأس العشري مثل `FP32` تماماً؛ لذا يمتلك النطاق الهائل نفسه ولا يحتاج غالباً إلى `GradScaler` بخلاف `FP16` ذي `5` بتات للأس فقط.
- **توازن `Gradient Accumulation`:** جمع التدرجات عبر `4` دفعات مجهرية بحجم `8` وقسمتها على `4` يكافئ رياضياً دفعة بحجم `32` مع استهلاك ربع ذاكرة التفعيلات فقط!

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تراكم التدرجات عبر `K` خطوات بدون قسمة الخسارة أو التدرجات على `K` | تضخّم التدرج الفعلي بمقدار `K` ضعف مما يعادل مضاعفة `lr` فجأة | قسمة خسارة كل دفعة مجهرية على `accum_steps` قبل `backward()` |
| تدريب `FP16` بدون `GradScaler` | تصفير التدرجات الصغيرة التي تقل عن `6.1e-5` (`Underflow`) وتوقف تعلّم الطبقات العميقة | تفعيل `GradScaler` مع `FP16` أو التحول إلى `BF16` إذا دعمه العتاد |
| إغفال وضع `DistributedSampler.set_epoch(epoch)` في `DDP` | تكرار ترتيب البيانات نفسه لكل بطاقة في كل حقبة وتراجع التعميم | استدعاء `sampler.set_epoch(epoch)` في بداية كل حقبة تدريب |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Documentation — Automatic Mixed Precision (AMP)](https://pytorch.org/docs/stable/amp.html) — المرجع الرسمي لاستخدام `autocast` و`GradScaler` واختيار `FP16` مقابل `BF16`.
- [PyTorch Tutorials — Getting Started with Distributed Data Parallel](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) — دليل إعداد العمليات الموزعة وتفادي أخطاء المزامنة في `DDP`.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Let's Build GPT from Scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) *(EN)* — *مضاعفة كفاءة التدريب عبر Mixed Precision وتجميع التدرجات.*
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN)* — *تشغيل التدريب الفعّال على معالجات GPU وإدارة الذاكرة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي السكربت تلاشي تدرج `1.5e-5` في `FP16` وإنقاذه عبر `GradScaler` مقارنة بسلامته في `BF16`، ويثبت تكافؤ `Gradient Accumulation` مع الدفعة الكاملة ثم يحاكي `DDP AllReduce` عبر `4` بطاقات.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/mixed_precision_ddp_sim.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التدريب الموزع والدقة المختلطة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] شرح سبب حدوث `Underflow` في `FP16` وغيابه في `BF16`.
- [ ] بيان سلوك `GradScaler` عند مواجهة `inf` مقابل اجتياز عدد خطوات آمنة متتالية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/mixed_precision_ddp_sim.py`](examples/mixed_precision_ddp_sim.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-representation-and-contrastive-learning/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-fine-tuning-strategies/README.md)
