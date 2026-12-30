[المحطة السابقة: آلية الانتباه والمحولات](../09-attention-and-transformers/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي للمستوى](../project-transfer-learn-cnn-or-transformer/README.md)

---

# المحطة 10 — `Transfer learning` | نقل التعلّم والضبط الدقيق والتصدير الإنتاجي (`Transfer Learning`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/10-transfer-learning/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معادلات الضبط التفاضلي وتجميد إحصائيات `BatchNorm` ونطاق `BF16` مقابل `FP16` + `45 د` تدريب مسبق وحفظ `SafeTensors` وتكييف ثنائي المراحل + `35 د` تشخيص خطافات التدرج و`detect_anomaly` وتصدير `ONNX Runtime` وإتمام `# TODO` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 09 — آلية الانتباه والمحولات](../09-attention-and-transformers/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/transfer_learning_stages.py`](examples/transfer_learning_stages.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_transfer_learning_checkpoint.py`](tests/test_transfer_learning_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في البيئات الإنتاجية نادراً ما نبدأ بتدريب شبكة عميقة من الصفر على بضع عشرات أو مئات من العينات المصنّفة؛ لأن سعة المعاملات تفوق حجم البيانات فتسقط الشبكة في الحفظ السطحي (`Overfitting`). يعالج **نقل التعلّم (`Transfer Learning`)** هذه الفجوة بإعادة توظيف **الشبكة الأساسية (`Pretrained Backbone`)** أو **مستخرج الميزات** المدرب مسبقاً على مجال مصدري غني، ثم تكييفه على المجال المستهدف عبر بروتوكول منضبط يمنع **النسيان الكارثي (`Catastrophic Forgetting`)** وتخريب إحصائيات `BatchNorm`، وينتهي بتصدير محمول خالٍ من `pickle` عبر **`SafeTensors`** و**`ONNX Runtime`**.

ينفّذ هذا المختبر في `PyTorch` أربع ركائز هندسية كاملة دون أي اختصارات:
- **تدريب مسبق فعلي وحفظ `SafeTensors` -> مقارنة `3` استراتيجيات على مجال مستهدف شحيح (`24` عينة تدريب):** تدريب مستخرج ميزات متبقٍ `Conv1dResidualBackbone` على مجال إشارات مصدري رباعي القنوات وحفظ أوزانه بصيغة `SafeTensors` مع بصمة `SHA-256`، ثم مقارنة: (1) التدريب من الصفر (`Scratch`)، (2) **المرحلة الأولى: المجسّ الخطي المجمّد (`Frozen Linear Probe`)** مع `requires_grad=False` وإثبات كمّي لماذا يُعدّ تجميد طبقات `BatchNorm` في وضع `.eval()` حتمياً لمنع تدمير المتوسطات الجارية، (3) **المرحلة الثانية: فك التجميد الجزئي بمعدلات تعلّم تفاضلية (`Differential Learning Rates`)** عبر مجموعات `AdamW` (`lr_backbone = 1e-4` مقابل `lr_head = 1e-3`).
- **التدريب بالدقة المختلطة (`torch.amp.autocast` مع `bfloat16`):** تشغيل تمرير فعلي تحت `torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)` وإثبات الفرق الجوهري بين نطاق الأس في `bfloat16` (`8` بت أس مثل `float32`) مقابل انعدام/طفح `float16` (`5` بت أس فقط، وهو سبب الحاجة إلى `GradScaler` مع `fp16`).
- **تشخيص الأعطال العصبية المنهجي (`Pathology Debugging`):** استخدام خطافات `register_forward_hook` و`register_full_backward_hook` لقياس معايير التفعيلات والتدرجات طبقة بطبقة وكشف انفجار التفعيلات، إلى جانب `torch.autograd.detect_anomaly()` لاقتناص مصدر `NaN` في المسار الخلفي بدقة.
- **تصدير إنتاجي خالٍ من `pickle` (`SafeTensors` + `torch.onnx.export` + `onnxruntime`):** تصدير النموذج المضبوط إلى `.onnx` عبر `onnxscript` والتحقق من **التطابق العددي (`max_abs_diff < 1e-4`)** داخل محرك `onnxruntime.InferenceSession`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **بروتوكول التكييف على بيانات محدودة** | **المرحلة 1: تجميد الشبكة الأساسية و`BatchNorm.eval()` + إحماء الرأس؛ المرحلة 2: فك التجميد التدريجي بمعدلات تفاضلية (`10x` أصغر للشبكة الأساسية)** | اكتفِ بالمرحلة 1 (`Linear Probe`) إذا كان حجم البيانات صغيراً جداً (`< 100` عينة) والمجال مشابهاً | فك تجميد كامل الشبكة من الخطوة صفر بمعدل تعلّم واحد مرتفع |
| **الدقة المختلطة (`Mixed Precision`)** | **`bfloat16` عبر `torch.amp.autocast` دون الحاجة إلى `GradScaler` على بطاقات `Ampere+` و`CPU` الحديثة** | استخدم `float16 + GradScaler` على بطاقات `T4 / Volta` الأقدم التي لا تدعم `bf16` عتادياً | تشغيل `float16` خام دون تحجيم خسارة فيتلاشى التدرج تحت `6e-5` إلى الصفر |
| **حفظ الأوزان والنشر العابر للمنصات** | **`safetensors.torch` للتخزين الآمن + `torch.onnx.export(dynamo=True)` مع `ONNX Runtime` للاستدلال** | استخدم `TorchScript` أو `TensorRT` فقط في بيئات استدلال متخصصة | نشر ملفات `pickle / .pt` غير موثوقة من مصادر خارجية أو دون اختبار تطابق عددي |

> **متى يفشل النقل المعرفي (`Negative Transfer / Domain Gap`)؟**
> 1. **الفجوة المجالية الحادة (`Severe Domain Gap`):** عندما تختلف البنية الإحصائية للبيانات المستهدفة جذرياً عن بيانات التدريب المسبق (مثل نقل مرشحات صور فوتوغرافية طبيعية إلى إشارات رادارية أو طبية ذات توزيع طيفي مغاير تماماً)، قد تقيّد الميزات المسبقة التعلّم بدلاً من تسريعه.
> 2. **فساد إحصائيات `BatchNorm` وتباين التطبيع المسبق:** تمرير عينات المجال المستهدف بمتوسط/تباين مختلف دون مطابقة التطبيع أو دون تثبيت `BatchNorm` في وضع `.eval()` يحطّم خرائط السمات قبل أن يبدأ الرأس بالتعلّم.
> 3. **توفر بيانات مستهدفة ضخمة ومختلفة الأهداف:** عندما تمتلك مئات الآلاف من العينات المصنّفة في مجال متخصص، قد يتعادل التدريب من الصفر أو يتفوّق على تكييف شبكة أساسية غير متوافقة ما لم تُستخدم تهيئة ذاتية الإشراف من نفس المجال.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    SRC["Source Domain (N=240)<br/>Pretrain Conv1d Residual"] --> ST["Save Backbone<br/>SafeTensors + SHA-256"]
    ST --> S1["Stage 1: Frozen Probe<br/>requires_grad=False + BN.eval()"]
    S1 --> S2["Stage 2: Partial Unfreeze<br/>AdamW Diff-LR (1e-4 / 1e-3)"]
    S2 --> AMP["AMP BF16 Autocast +<br/>Forward/Backward Hooks"]
    AMP --> ONNX["torch.onnx.export -> ONNX Runtime<br/>Parity < 1e-4"]
```

### 1. قاعدة التحديث بمعدلات التعلّم التفاضلية (`Differential Learning Rates`)

نفصل معاملات الشبكة إلى مجموعتين في `AdamW`: معاملات الطبقات المفكوكة من مستخرج الميزات $\theta_{\text{bb}}$ بمعدل تعلّم صغير $\eta_{\text{bb}}$، ومعاملات رأس التصنيف الجديد $\theta_{\text{head}}$ بمعدل تعلّم أكبر $\eta_{\text{head}} \approx 10\,\eta_{\text{bb}}$:

$$\theta_{\text{bb}}^{(t+1)} = (1 - \eta_{\text{bb}}\lambda)\theta_{\text{bb}}^{(t)} - \eta_{\text{bb}}\frac{\hat{m}_{\text{bb}}^{(t)}}{\sqrt{\hat{v}_{\text{bb}}^{(t)}} + \epsilon}, \qquad \theta_{\text{head}}^{(t+1)} = (1 - \eta_{\text{head}}\lambda)\theta_{\text{head}}^{(t)} - \eta_{\text{head}}\frac{\hat{m}_{\text{head}}^{(t)}}{\sqrt{\hat{v}_{\text{head}}^{(t)}} + \epsilon}$$

يحفظ هذا الفصل البنية التمثيلية المسبقة من النسيان الكارثي مع السماح للرأس الجديد بالتقارب السريع.

### 2. انجراف المتوسط الجاري لطبقة `BatchNorm` أثناء الضبط الدقيق

حتى عند ضبط `requires_grad=False`، إذا بقيت طبقة `BatchNorm` في وضع `.train()` فإن كل دفعة صغيرة من المجال المستهدف تحدّث المتوسط الجاري $\mu_{\text{run}}$ بالزخم $\alpha$ (`0.1` افتراضياً):

$$\mu_{\text{run}}^{(t+1)} = (1 - \alpha)\,\mu_{\text{run}}^{(t)} + \alpha\,\mu_{\text{batch}}$$

على دفعة مستهدفة مزاحة أو صغيرة الحجم ينجرف $\mu_{\text{run}}$ سريعاً عن توزيع التدريب المسبق، فتنكسر الميزات المستخرجة؛ والحل هو تثبيت طبقات `BatchNorm` للشبكة الأساسية في وضع `.eval()` أثناء التجميد والضبط شحيح البيانات.

### 3. مقارنة النطاق الديناميكي بين `bfloat16` و`float16`

يُحسم استقرار الدقة المختلطة بعدد بتات الأس (`Exponent Bits`) لا بعدد بتات الكسر العشري (`Mantissa`):

$$\text{FP16 (1 sign, 5 exp, 10 mantissa):} \quad [6.1\times 10^{-5},\; 6.55\times 10^{4}]$$

$$\text{BF16 (1 sign, 8 exp, 7 mantissa):} \quad [1.18\times 10^{-38},\; 3.39\times 10^{38}]$$

بسبب ضيق نطاق `FP16` تنعدم التدرجات الصغيرة مثل $10^{-8}$ إلى صفر (`Underflow`) وتطفح القيم الكبيرة مثل $10^{5}$ إلى $\infty$ (`Overflow`)، ولذلك يحتاج `FP16` إلى `GradScaler` بينما يعمل `BF16` بسلاسة ضمن نطاق `FP32` الكامل.

---

## 3. أعطال نقل التعلّم والتصدير الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان `backbone.eval()` لطبقة `BatchNorm` مع `requires_grad=False`** | تدهور مفاجئ في دقة التحقق رغم تجميد الأوزان | استمرار تحديث `running_mean/running_var` على دفعات هدف صغيرة أو مزاحة | استدعاء `set_backbone_bn_eval()` صراحةً بعد `model.train()` في كل حقبة |
| **2. فك التجميد المبكر بمعدل تعلّم واحد مرتفع** | نسيان كارثي وانهيار الدقة إلى مستوى التدريب من الصفر | تدرجات عشوائية عنيفة من رأس غير مدرب تُخرب مرشحات مستخرج الميزات | إحماء الرأس أولاً (`Warmup`) ثم فك تجميد جزئي بمعدل `lr_backbone = 0.1 * lr_head` |
| **3. ظهور `NaN` صامت أثناء التدريب دون معرفة الطبقة المسببة** | خسارة `NaN` وتدمير جميع الأوزان خلال خطوة واحدة | انعدام رصد التفعيلات والتدرجات أو غياب `detect_anomaly` وقت التصحيح | تسجيل `forward/backward hooks` وتفعيل `torch.autograd.detect_anomaly()` في الاختبارات |
| **4. اختلاف مخرجات النموذج بعد تصديره إلى `ONNX`** | تراجع صامت في الإنتاج مقارنةً بدقة `PyTorch` | ترك النموذج في وضع `.train()` قبل التصدير أو غياب اختبار التطابق العددي | استدعاء `model.eval()` قبل `torch.onnx.export` والتحقق من `max_abs_diff < 1e-4` في `ONNX Runtime` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** مع دعم `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنيات الدقة (`Scratch` مقابل `Frozen Linear Probe` مقابل `Differential-LR Fine-Tuning`)، ومخطط خطافات التفعيل (`Healthy` مقابل `Exploding Pathology`)، ومخطط التطابق العددي بين `PyTorch` و`ONNX Runtime`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/transfer_learning_stages.py --out /tmp/sdc_t03_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_transfer_learning_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأدلة رسمية
- [PyTorch Tutorials — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — الدليل التطبيقي الرسمي للمقارنة بين تجميد مستخرج الميزات والضبط الدقيق.
- [PyTorch Documentation — Automatic Mixed Precision (`torch.amp`)](https://docs.pytorch.org/docs/stable/amp.html) — التوثيق الرسمي لدالة `torch.amp.autocast` والفرق العملي بين `bfloat16` و`float16 + GradScaler`.
- [PyTorch Documentation — ONNX Export (`torch.onnx`)](https://docs.pytorch.org/docs/stable/onnx.html) — الدليل الرسمي لتصدير نماذج `PyTorch` عبر `dynamo=True` و`onnxscript`.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ وتحميل الأوزان دون مخاطر `pickle`.
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/) — مرجع تشغيل الاستدلال المحمول عالي الأداء عبر `InferenceSession`.
- [Stanford CS231n — Transfer Learning Notes](https://cs231n.github.io/transfer-learning/) — مصفوفة القرار الهندسية حسب حجم البيانات المستهدفة والتشابه المجالي.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN — مسار عملي شامل لتدريب وتكييف النماذج في `PyTorch`)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — استراتيجيات نقل التعلّم والضبط الدقيق وتصحيح التدريب العميق)*.

---

[المحطة السابقة: آلية الانتباه والمحولات](../09-attention-and-transformers/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي للمستوى](../project-transfer-learn-cnn-or-transformer/README.md)
