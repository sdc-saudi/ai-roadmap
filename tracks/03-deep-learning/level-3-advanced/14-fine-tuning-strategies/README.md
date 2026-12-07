[⬅️ المحطة السابقة](../13-distributed-and-mixed-precision-training/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-debugging-and-interpretability/README.md)

---

# المحطة 14 — `Fine-tuning strategies` | استراتيجيات الضبط الدقيق (Fine-Tuning)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/14-fine-tuning-strategies/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/lora_adapter_finetune.py`](examples/lora_adapter_finetune.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الضبط الدقيق الكامل (`Full Fine-Tuning`) لنماذج تحوي مليارات المعاملات يتطلب مضاعفة الذاكرة لتخزين التدرجات وحالات `Adam`، مما يجعله غير عملي عند تعدد المهام أو محدودية البطاقات.  
تحل تقنيات **الضبط الفعّال للمعاملات (`PEFT`)** مثل **`LoRA`** هذه المعضلة بتجميد الأوزان الأصلية `W_0` وتدريب مصفوفتين منخفضتي الرتبة `B @ A` فقط، لتقليص المعاملات المدرّبة إلى أقل من `1%` مع قابلية الدمج الصفري الكلفة وقت الاستدلال.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم التحليل منخفض الرتبة `W_eff = W_0 + (alpha / r) * B @ A` وحساب نسبة التوفير في المعاملات القابلة للتدريب.
2. تطبيق قاعدة التهيئة الأساسية في `LoRA`: تهيئة `A` عشوائياً (`Gaussian`) و`B` بالأصفار (`Zeros`) لضمان التطابق في الخطوة `0`.
3. كتابة مسار أمامي وخلفي يحدّث `A` و`B` فقط مع ضمان بقاء `W_0` مجمدة تماماً.
4. المقارنة الهندسية بين `Full Fine-Tuning` و`LoRA` و`QLoRA` (تكميم `4-bit NF4` للأوزان المجمدة + محولات `BF16`).

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار LoRA المتوازي وتجميد الأوزان الأصلية W_0

```mermaid
flowchart LR
    X["Input x"] --> W0["Frozen Pretrained W_0<br/>(No Grads · 0 Optimizer Memory)"]
    X --> A["Trainable Matrix A (r x in)<br/>Gaussian Init"]
    A --> B["Trainable Matrix B (out x r)<br/>Zero Init -> delta_W=0 at step 0"]
    B --> SC["Scale by alpha / r"]
    W0 --> SUM["Output = W_0*x + (alpha/r)*B*A*x"]
    SC --> SUM
```

- **لماذا تبدأ `B` بالأصفار؟** لكي تكون مصفوفة التعديل `delta_W = B @ A = 0` في اللحظة الأولى للتدريب، فيبدأ النموذج بنفس سلوك النموذج المدرّب مسبقاً دون صدمة عشوائية.
- **الدمج بدون زمن إضافي (`Zero Inference Latency`):** بعد انتهاء التدريب، يمكن جمع `W_merged = W_0 + (alpha / r) * (B @ A)` مرة واحدة، فيعمل النموذج بالسرعة الأصلية نفسها!

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تهيئة كل من `A` و`B` بالأصفار معاً | انعدام التدرجات العائدة إلى `A` لأن `d_A` يعتمد على `B` فتتوقف المصفوفتان عن التعلم للأبد | تهيئة `A` توزيعاً غاوسياً عشوائياً وتهيئة `B` بالأصفار فقط |
| إغفال قياس أثر الرتبة `r` ومعامل التحجيم `alpha` معاً | تغيّر مفاجئ في سعة التحديث عند تغيير `r` إذا لم يُضبط `alpha/r` | تثبيت نسبة `alpha / r` (مثلاً `alpha = 2 * r`) عند إجراء تجارب المقارنة |
| تطبيق `LoRA` على طبقة واحدة هامشية بدلاً من إسقاطات الانتباه وشبكة التغذية الأمامية (`FFN`) | عدم كفاية قدرة التكيف مع المهام المعقدة | استهداف مصفوفات `q_proj, v_proj, k_proj, o_proj` وطبقات `MLP` حسب ميزانية الذاكرة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Hu et al. — LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — الورقة البحثية الأصلية التي قدّمت محوّلات `LoRA` وإمكانية دمجها وقت الاستدلال.
- [Hugging Face — PEFT Documentation](https://huggingface.co/docs/peft/index) — الدليل العملي لتطبيق `LoRA` و`QLoRA` وضبط معاملات `r` و`alpha` و`target_modules`.


### ج) شروحات فيديو مختارة (YouTube)
- [Standarity — What is LoRA (Low-Rank Adaptation)?](https://www.youtube.com/watch?v=ppeT2V7n6r0) *(EN)* — *شرح واضح لتقنية LoRA والضبط الدقيق منخفض الرتبة.*
- [IBM Technology — RAG vs Fine-Tuning vs Prompt Engineering](https://www.youtube.com/watch?v=zYGDpG-pTho) *(EN)* — *متى نختار الضبط الدقيق مقابل التلقين أو الاسترجاع.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال طبقة `LoRALinear` كاملة تثبت أن الخرج عند الخطوة `0` يطابق `W_0` تماماً، وتدرّب `A` و`B` مع تحقق صارم من بقاء `W_0` مجمدة، وتعرض جدول التوفير الهائل لمصفوفات `4096×4096`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/lora_adapter_finetune.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — استراتيجيات الضبط الدقيق (Fine-Tuning) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تفسير سبب تهيئة `B=0` و`A~N(0, sigma^2)` رياضياً.
- [ ] حساب نسبة المعاملات المدرّبة `r * (d_in + d_out) / (d_in * d_out)` لرتب مختلفة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/lora_adapter_finetune.py`](examples/lora_adapter_finetune.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-distributed-and-mixed-precision-training/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-debugging-and-interpretability/README.md)
