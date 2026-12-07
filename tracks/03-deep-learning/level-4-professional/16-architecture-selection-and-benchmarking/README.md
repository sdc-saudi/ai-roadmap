[⬅️ المحطة السابقة](../../level-3-advanced/15-debugging-and-interpretability/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-efficient-inference-and-compression/README.md)

---

# المحطة 16 — `Architecture selection and benchmarking` | اختيار المعمارية والقياس المعياري

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/16-architecture-selection-and-benchmarking/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتقدم — المحطات `11`–`15`](../../level-3-advanced/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/arch_pareto_benchmark.py`](examples/arch_pareto_benchmark.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

اختيار المعمارية الأعلى دقة في الأبحاث دون النظر إلى ميزانية الحوسبة والذاكرة وزمن الاستدلال قد يؤدي إلى نموذج يستحيل تشغيله ضمن اتفاقيات مستوى الخدمة (`SLO`).  
في الهندسة الاحترافية يُقارن كل من `MLP` و`CNN` و`Transformer` كمياً عبر عدد المعاملات، العمليات الحسابية (`FLOPs`)، ذاكرة التفعيلات، وبصمة التحيزات الاستقرائية لاختيار النماذج الواقعة على **الحد الأمثل (`Pareto Frontier`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. المفاضلة المعمارية بناءً على بنية البيانات: الجداول (`MLP/Tabular`) مقابل المكانية (`CNN`) مقابل التسلسلات العامة (`Transformer`).
2. حساب البصمة الحسابية لكل معمارية: `Params`، `FLOPs` (خصوصاً نمو `O(L^2)` في الانتباه مقابل `O(L)` في الالتفاف)، و`Activation Memory`.
3. تنفيذ مصفّي **الحد الأمثل لباريتو (`Pareto Frontier`)** الذي يستبعد النماذج المهيمن عليها تحت حد التأخير المعتمد (`Latency SLO`).
4. إدراك أن زمن الاستدلال الفعلي قد يكون مقيداً بعرض نطاق الذاكرة (`Memory-Bandwidth Bound`) وليس بالعمليات الحسابية فقط.

---

## 3. الشرح المفاهيمي والتقني المركز

### منهجية اختيار المعمارية عبر القياس المعياري وحدود باريتو

```mermaid
flowchart LR
    REQ["Task Domain + Latency/VRAM SLO"] --> CAND["Profile Candidates<br/>MLP · CNN · Transformer"]
    CAND --> MET["Measure Params, FLOPs,<br/>Activation MB, Est Latency"]
    MET --> FLT{"Meets Latency SLO?"}
    FLT -- "No" --> REJ["Discard / Compress"]
    FLT -- "Yes" --> PAR["Pareto Frontier Selection<br/>Max Accuracy per Latency Budget"]
```

- **التحيّز الاستقرائي مقابل السعة:** تتطلب المحولات (`Transformers`) بيانات أكبر لتعلّم العلاقات المحلية التي تلتقطها `CNN` فطرياً عبر المرشحات، لكنها تتفوق عند توفر بيانات ضخمة وارتباطات بعيدة المدى.
- **العمليات ليست وحدها الزمن:** طبقة بتكرار ذاكرة مرتفع (`Memory-Bound` مثل `LayerNorm` أو الانتباه الطويل) قد تبطئ المعالج رغم انخفاض عدد عمليات `FLOPs` لديها مقارنة بالضرب المصفوفي الكثيف.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| اختيار نموذج بضخامة `FLOPs` عالية دون حساب نمو ذاكرة `seq_len^2` | انهيار الخدمة عند ورود مدخلات أطول من متوقع التقييم | محاكاة أسوأ طول إدخال (`Worst-Case Sequence Length`) في القياس المعياري |
| مقارنة زمن النماذج على `batch_size=1` فقط أو `CPU` بدون تسخين (`Warmup`) | قراءات مضللة بسبب تكلفة التهيئة الأولية وعدم تشبع نواة المعالج | تسخين المحرك أولاً وأخذ الوسيط والنسبة المئوية `p95` عبر دفعات واقعية |
| إغفال خط الأساس البسيط (`MLP / Small CNN`) قبل اعتماد `Transformer` ثقيل | دفع تكلفة تشغيل عالية لمهمة يحلها نموذج أصغر وأسرع بعشر مرات | إدراج خط أساس خفيف دائماً في جدول `Pareto` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Tutorials — PyTorch Profiler Recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — الطريقة القياسية لتتبع زمن وذاكرة كل عامل داخل `PyTorch`.
- [Dosovitskiy et al. — An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) — تحليل المفاضلة بين التحيز الاستقرائي في الشبكات الالتفافية (`CNN`) ومرونة معمارية `Transformer` عبر حجم البيانات.


### ج) شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Attention Is All You Need (Math & Code)](https://www.youtube.com/watch?v=bCz4OMemCcA) *(EN)* — *حساب المعاملات والمقارنة الهندسية بين المعماريات.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *المفاضلة بين الدقة وزمن الاستدلال وحجم الذاكرة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محلل `ArchProfile` لحساب المعاملات و`FLOPs` وذاكرة التفعيلات والزمن التقديري لكل من `MLP` و`CNN` و`Transformer`، ثم يستخرج الحدود المثلى `pareto_frontier` تحت سقف `25ms`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/arch_pareto_benchmark.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختيار المعمارية والقياس المعياري (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] شرح لماذا تنمو عمليات المحوّل تربيعياً مع طول التسلسل `seq_len`.
- [ ] تفسير مفهوم النموذج المهيمن عليه (`Dominated Model`) في تحليل باريتو.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/arch_pareto_benchmark.py`](examples/arch_pareto_benchmark.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-debugging-and-interpretability/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-efficient-inference-and-compression/README.md)
