[⬅️ المحطة السابقة](../17-reliability-and-disaster-recovery/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../19-governance-and-release-gates/README.md)

---

# المحطة 18 — `Cost and performance optimization` | تحسين التكلفة والأداء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 17 — الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

غالباً ما تُنفق فرق تعلّم الآلة (`ML`) أضعاف الميزانية اللازمة على عتاد `GPU` يعمل بنصف طاقته بدقة `FP32/FP16` وبحجم دفعة `batch=1`.  
تجمع هندسة **FinOps للاستدلال** بين تقنيات **التكميم (`INT8 Quantization`)** لرفع الإنتاجية وتقليص الذاكرة، **تجميع الدفعات (`Batch Sizing`)** لزيادة الاستغلال، والاستفادة الذكية من **النسخ الفورية (`Spot Instances`)**، ثم اختيار نقاط التشغيل المثلى على **حد باريتو (`Pareto Frontier`)** التي تحقق أقل تكلفة لكل مليون تنبؤ دون كسر حدود الكمون والدقة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. نمذجة **التكلفة لكل مليون تنبؤ (`Cost per 1M Predictions`)** باحتساب سعر الساعة، سرعة المعالجة (`Throughput RPS`)، ومعدل الاستغلال.
2. قياس أثر **تكميم `INT8`** وتغيير حجم الدفعة (`Batch Size`) على تسريع الكمون وزيادة الإنتاجية مقابل تغير الدقة الطفيف.
3. الموازنة بين **`On-Demand` و`Spot Instances`** مع تضمين هامش أمان للتشغيل الاحتياطي عند سحب نسخ `Spot`.
4. استخراج **حد باريتو (`Pareto Frontier`)** من بين إعدادات العتاد والدقة المؤهلة لاختيار البديل الهندسي الأمثل.

---

## 3. الشرح المفاهيمي والتقني المركز

### مصفوفة اختيار العتاد والتكميم (ML Inference FinOps)

```mermaid
flowchart LR
    PROF["Candidate Profiles<br/>(CPU / GPU · FP16 / INT8 · Batch · Spot)"] --> FLT["1. SLO & Quality Filter<br/>(p95 <= 120ms & Accuracy >= 0.90)"]
    FLT --> COST["2. Compute Cost per 1M Predictions"]
    COST --> PAR["3. Pareto Frontier<br/>(Cost vs p95 Latency)"]
    PAR --> BEST["Optimal Production Config"]
```

### أبرز رافعات التوفير في الاستدلال

| الرافعة | التحسن النموذجي | القيد الذي يجب مراقبته |
| :--- | :--- | :--- |
| **التكميم (`FP16 -> INT8`)** | مضاعفة الإنتاجية (`Throughput`) حتى `1.8×–2.2×` وتقليص ذاكرة `VRAM` للنصف | التحقق من بقاء فجوة الدقة فوق الحد المعتمد (`<= 0.5%` هبوط) |
| **التجميع الدفعي (`Dynamic Batching`)** | رفع الاستفادة من المعالج (`Batch 1 -> 8`) وخفض سعر الطلب | ارتفاع طفيف في زمن التجميع داخل حد المئين `p95` |
| **النسخ الفورية (`Spot`)** | خفض تكلفة الساعة حتى `~65%` مقارنة بخيار `On-Demand` | الاحتفاظ بنسخ `Fallback On-Demand` احتياطية للطلبات الحرجة وقت الاسترجاع |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| المقارنة بسعر الساعة للخادم (`$/hr`) بدلاً من التكلفة لكل مليون تنبؤ | اختيار عتاد أرخص في الساعة لكنه أبطأ بكثير فيصبح أغلى فعلياً للطلب | توحيد القياس عبر مقياس **`Cost / 1M Predictions`** |
| تشغيل كامل حركة الإنتاج الحرجة على `Spot` دون احتياطي | انقطاع مفاجئ عند سحب الموارد السحابية في ساعات الذروة | تقسيم الحمل (`Base On-Demand + Burst Spot`) وتضمين هامش الاحتياط في النمذجة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — تحسين الأداء وزمن الاستدلال وتكلفة البنية التحتية في الإنتاج.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تقنيات التكميم وضبط العتاد وتخفيض تكلفة تشغيل النماذج.

### ب) مصادر إضافية مختارة
- [FinOps Foundation — Cloud & AI Cost Optimization](https://www.finops.org/) — منهجية ربط الأداء الهندسي بتكلفة الوحدة التشغيلية.
- [Google Cloud Architecture — Best Practices for Implementing ML](https://cloud.google.com/architecture/best-practices-for-implementing-machine-learning-on-google-cloud) — إرشادات موازنة الكمون والتكلفة وحجم الدفعات في التقديم.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *خفض كلفة الاستدلال وحجم الذاكرة مع الحفاظ على سرعة الخدمة.*
- [Standarity — What is Post-Training Quantization?](https://www.youtube.com/watch?v=vBJlhIxMO3Y) *(EN)* — *تحسين الأداء الإنتاجي باستخدام تكميم النماذج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقيّم المثال ستة إعدادات استدلال مختلفة (`CPU-FP32` و`GPU-FP16-OnDemand` و`GPU-INT8-OnDemand` و`GPU-INT8-Spot` و`Batched-INT8-Spot` و`Aggressive-INT4-Spot`)، يستبعد الإعدادات التي تكسر حد الجودة أو المئين `p95`، ثم يحسب التكلفة لكل مليون تنبؤ ويستخرج نقاط **حد باريتو (`Pareto Frontier`)**.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/finops_inference_optimizer.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص هامش الذاكرة وتقدير التوفير الشهري (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب `Cost per 1M Predictions` ومقارنته مع `$/hr`.
- [ ] فهم استخراج `Pareto Frontier` بين التكلفة والكمون مع ثبات قيود الجودة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-reliability-and-disaster-recovery/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../19-governance-and-release-gates/README.md)
