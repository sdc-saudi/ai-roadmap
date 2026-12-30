[المحطة السابقة: بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المبتدئ](../project-train-compare-basic-neural-nets/README.md)

---

# المحطة 05 — `Training loops` | حلقات التدريب في PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/05-training-loops/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`30 د` عقد الخطوات الخمس ومعادلات فجوة التعميم والتوقف المبكر و`Inverted Dropout` + `55 د` بناء `Dataset/DataLoader` واختبار حفظ دفعة واحدة والتوقف المبكر الفعلي عبر `SafeTensors` + `45 د` مقارنة `Dropout + AdamW WD` وتحدي `# TODO` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 04 — بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pytorch_style_training_loop.py`](examples/pytorch_style_training_loop.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_training_loops_checkpoint.py`](tests/test_training_loops_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

كثيراً ما تُبنى حلقات تدريب تعليمية بلا `PyTorch` فعلي، أو على بيانات خطية سهلة الانفصال، أو بتوقف مبكر يُوقِف الحلقة عند تدهور خسارة التحقق **دون أن يحفظ فعلياً أفضل نقطة فحص أو يستعيد أوزانها**، فيخرج المهندس في النهاية بأوزان الحقبة الأخيرة الأسوأ أداءً! كما ينفق المبتدئون ساعات من حسابات `GPU` قبل التحقق من أن النموذج قادر أصلاً على تقليص الخسارة على دفعة واحدة صغيرة، وهو ما يفضح أخطاء الأبعاد أو تسرب التسميات أو تجميد التدرجات خلال ثوانٍ.

تبني هذه المحطة عقد حلقة تدريب `PyTorch` الإنتاجية القياسية على **بيانات حلزونية غير خطية من 3 فئات (`SpiralDataset`)** باستخدام **`Dataset` + `DataLoader` + `nn.Module` + `SafeTensors`**:
- **عقد التدريب القياسي ذو الخطوات الخمس:** `optimizer.zero_grad(set_to_none=True)` -> التمرير الأمامي -> دالة الخسارة -> `loss.backward()` + `clip_grad_norm_` -> `optimizer.step()` + جدولة معدل التعلّم.
- **عقد التقييم الصارم:** الفصل التام بين `model.train()` وبين `model.eval()` + `torch.inference_mode()` مع إثبات حتمية مخرجات التقييم مقابل عشوائية `Dropout` أثناء التدريب.
- **اختبار حفظ دفعة واحدة الإلزامي (`Overfit-a-Single-Batch`):** إثبات هبوط الخسارة إلى `< 0.05` ودقة `>= 99%` على دفعة واحدة قبل إطلاق التدريب الكامل.
- **توقف مبكر فعلي مع حفظ واستعادة عبر `SafeTensors`:** حفظ أفضل أوزان التحقق عبر `safetensors.torch.save_file` واستعادتها فعلياً عبر `load_file` والتحقق من تطابق خسارة التحقق المستعادة مع أفضل خسارة مسجلة.
- **تجربة التعميم (`Dropout + AdamW Weight Decay`):** مقارنة فجوة التعميم (`Val Loss - Train Loss`) بين نموذج منظّم (`Dropout=0.20` و`WD=4e-2`) ونموذج غير منظّم (`0 / 0`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مسح التدرجات قبل كل خطوة** | **`optimizer.zero_grad(set_to_none=True)`** | احتفظ بالتراكم لعدد `K` خطوات فقط عند استخدام `Gradient Accumulation` | نسيان `zero_grad` فتتراكم التدرجات عبر الدفعات وتنفجر الخسارة |
| **وضع التقييم والاستدلال** | **`model.eval()` داخل سياق `torch.inference_mode()`** | استخدم `torch.no_grad()` فقط إذا احتجت لاحقاً تعديل الموتر الناتج في موضع `autograd` | تقييم النموذج في وضع `train()` مما يُبقي `Dropout` نشطاً ويفسد دقة القياس |
| **حفظ واستعادة نقاط الفحص** | **`safetensors.torch.save_file` للأوزان + ملف `JSON` للحالة والبيانات الوصفية** | استخدم `torch.save` فقط لحالة المحسّن والجدولة في استئناف التدريب الموثوق محلياً | تحميل ملفات `.pt/.pkl` غير موثوقة (`pickle RCE`) أو إيقاف التدريب دون استعادة أفضل وزن |
| **اختبار السلامة قبل التدريب الكامل** | **تشغيل `overfit_single_batch` حتى `loss < 0.05` على `CPU` أو `GPU` مصغر** | تخطّه فقط في اختبارات إعادة تشغيل سريعة لنفس خط التدريب المثبت مسبقاً | إطلاق تدريب طويل على `GPU` قبل التحقق من قدرة الشبكة على حفظ دفعة واحدة |

> **قائمة فحص قبل إطلاق أي تدريب `GPU` مكلف**
> 1. **تحقق من خسارة البداية العشوائية:** في تصنيف متوازن من $C$ فئات يجب أن تقارب الخسارة الأولى $\ln(C)$ (مثلاً $\ln(3) \approx 1.099$)؛ أي انحراف حاد يعني خطأ في التهيئة أو تسرباً أو تطبيق `Softmax` مرتين.
> 2. **اجتز اختبار حفظ دفعة واحدة (`Overfit 1 Batch`):** أوقف `Dropout` و`Weight Decay` وتأكد من هبوط الخسارة إلى `< 0.05` خلال عشرات الخطوات.
> 3. **تأكّد من ثبات البذور وعزل تطبيع البيانات:** احسب متوسط وانحراف المعايرة على شريحة `Train` وحدها وطبّقهما على `Val/Test`.
> 4. **فعّل الحفظ الآمن والاستعادة الفعلية (`SafeTensors`):** اختبر حفظ واستعادة نقطة الفحص فعلياً على عينة صغيرة وتأكد من تطابق `logits` قبل حجز ساعات `GPU`.
> 5. **راقب معيار التدرج وفجوة التعميم:** سجّل `grad_norm` قبل القص وقارن `train_loss` و`val_loss` مبكراً لاكتشاف فرط التخصيص.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart TD
    OV["1. Overfit-a-Single-Batch<br/>Sanity Check (loss < 0.05)"] --> EP["2. Epoch Start<br/>model.train() + DataLoader(shuffle=True)"]
    EP --> STEP5["3. Canonical 5-Step Contract<br/>zero_grad(set_to_none) -> fwd -> loss -> bwd+clip -> step"]
    STEP5 --> EVAL["4. Strict Eval Contract<br/>model.eval() + torch.inference_mode()"]
    EVAL --> ES{"Val Loss < Best - delta?"}
    ES -- "Yes" --> SAVE["Save Best via SafeTensors<br/>Reset patience counter"]
    ES -- "No" --> PAT{"wait >= patience?"}
    PAT -- "No" --> EP
    PAT -- "Yes" --> RESTORE["5. Load Best SafeTensors Weights<br/>Verify exact val_loss restoration"]
```

### 1. فجوة التعميم ومعيار التوقف المبكر

تُقاس **فجوة التعميم (`Generalization Gap`)** عند الحقبة $t$ بالفرق بين خسارة التحقق وخسارة التدريب:

$$\Delta_{\text{gen}}(t) = \mathcal{L}_{\text{val}}(t) - \mathcal{L}_{\text{train}}(t)$$

يحدّث **التوقف المبكر (`Early Stopping`)** أفضل نقطة فحص محفوظة على القرص فقط عند تحقق تحسن جوهري أكبر من $\delta > 0$:

$$\mathcal{L}_{\text{val}}(t) < \mathcal{L}_{\text{val}}^* - \delta \implies \theta^* \leftarrow \theta_t,\quad \text{wait} \leftarrow 0$$

وعندما يبلغ العداد `wait == patience` تتوقف الحلقة وتُستعاد الأوزان المحفوظة $\theta^*$ من ملف `.safetensors` بدلاً من أوزان الحقبة الأخيرة $\theta_t$.

### 2. تحجيم الإسقاط المعكوس (`Inverted Dropout`)

أثناء وضع التدريب `model.train()` يُسقط `nn.Dropout(p)` كل عصبون باحتمال $p$ عبر قناع برنولي $m_i \sim \text{Bernoulli}(1 - p)$ ويُعيد تحجيم الباقي بمعامل $\frac{1}{1 - p}$:

$$\tilde{h}_i = \frac{m_i \cdot h_i}{1 - p} \implies \mathbb{E}\!\left[\tilde{h}_i\right] = \frac{(1 - p)\, h_i}{1 - p} = h_i$$

بهذا التحجيم المعكوس يبقى التوقع الرياضي للخرج مطابقاً تماماً لوضع التقييم `model.eval()` دون الحاجة لأي ضرب إضافي وقت الاستدلال.

---

## 3. أعطال حلقات التدريب الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. توقف مبكر صوري لا يستعيد الأوزان** | النموذج النهائي أسوأ من `best_val_loss` المسجّلة | تتبع `best_val_loss` كرقم فقط دون حفظ/استعادة `state_dict` | حفظ أفضل `state_dict` عبر `safetensors.torch.save_file` واستعادته عبر `load_file` عند نهاية التدريب |
| **2. تقييم عشوائي غير مستقر** | اختلاف `val_loss` عند تكرار تقييم نفس النموذج على نفس البيانات | نسيان `model.eval()` فيبقى `Dropout` يغيّر المخرجات عشوائياً | تغليف التقييم دائماً عبر `model.eval()` و`@torch.inference_mode()` |
| **3. استنزاف الذاكرة (`OOM`) أثناء التقييم** | ارتفاع استهلاك `RAM/VRAM` في حلقة التحقق أو جمع الخسارة | تراكم موتر `loss` المرتبط برسم `autograd` داخل متغير التجميع | استخدام `torch.inference_mode()` واستخراج القيمة الرقمية عبر `float(loss.item())` |
| **4. تجاهل اختبار حفظ دفعة واحدة** | خسارة ثابتة حول $\ln(C)$ طوال عشرات الحقب | خطأ في التسميات أو نسيان `optimizer.step()` أو تجميد المعاملات | تشغيل `overfit_single_batch` كبوابة إجبارية قبل التدريب الكامل |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)** لانهيار الخسارة في اختبار الدفعة الواحدة، ومنحنى `Train/Val` مع نجمة أفضل نقطة فحص `SafeTensors`، ومقارنة فجوة التعميم بين النموذج المنظّم وغير المنظّم، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/pytorch_style_training_loop.py --out /tmp/sdc_t03_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_training_loops_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Tutorials — Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) — المرجع الرسمي لكتابة حلقة التدريب والاختبار القياسية في `PyTorch`.
- [PyTorch Tutorials — Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) — تغليف البيانات داخل `Dataset` و`DataLoader` والخلط المنضبط للدفعات.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ واستعادة أوزان النماذج بأمان وسرعة دون `pickle`.
- [Andrej Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — الدليل الهندسي المرجعي لاختبار حفظ دفعة واحدة وتشخيص حلقات التدريب.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN — بناء حلقة التدريب الكاملة والتقييم وحفظ النماذج في `PyTorch`)*.
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN — تتبّع خطوات `zero_grad` والانتشار العكسي وتحديث الأوزان خطوة بخطوة)*.

---

[المحطة السابقة: بناء الانتشار العكسي برمجياً](../04-backpropagation-implementation/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المبتدئ](../project-train-compare-basic-neural-nets/README.md)
