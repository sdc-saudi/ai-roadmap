[المحطة السابقة: التنظيم والتطبيع](../06-regularization-and-normalization/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md)

---

# المحطة 07 — `CNN architectures` | معماريات الشبكات الالتفافية (CNNs)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/07-cnn-architectures/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` معادلات الالتفاف ثنائي البعد والحقل الاستقبالي ونسبة خفض `Depthwise-Separable` + `55 د` حاسبة الحقل الاستقبالي والتحقق عبر تدرجات `Autograd` وبناء `ResNetPreAct` و`ConvNeXt` + `45 د` مقارنة ثبات الإزاحة ضد `FlatMLP` وتحدي `# TODO` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 06 — التنظيم والتطبيع](../06-regularization-and-normalization/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cnn_and_resnet_blocks.py`](examples/cnn_and_resnet_blocks.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_cnn_architectures_checkpoint.py`](tests/test_cnn_architectures_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تعالج هذه المحطة الالتفاف (`Conv1d`/`Conv2d`) بوصفه **انحيازاً استقرائياً مكانياً قابلاً لإعادة الاستخدام (`Spatial Inductive Bias`)** في الصور والإشارات الصوتية والسلاسل متعددة القنوات، وليس مجرد مرشح حواف أحادي القناة (`Sobel`)، مع إحالة مهام الرؤية الحاسوبية الكاملة (كالكشف والتجزئة والنماذج البصرية اللغوية) إلى [المسار 06 — الرؤية الحاسوبية](../../../06-computer-vision/README.md). وعندما تُسطّح خريطة مكانية داخل طبقة كثيفة (`FlatMLP`) تضيع خاصية **التكافؤ مع الإزاحة (`Translation Equivariance`)** فتفشل الشبكة في تمييز النمط نفسه عند تحركه بضع بكسلات فقط.

يبني هذا المختبر باستخدام `PyTorch` ثلاثة أركان أساسية لهندسة المعماريات الالتفافية الحديثة:
- **حاسبة الحقل الاستقبالي الدقيقة والتحقق عبر `Autograd`:** اشتقاق معادلة التكرار $r_l$ والتحقق منها تجريبياً بقياس الدعم غير الصفري لتدرج البكسل المركزي `|d(y_center)/dx|` عبر مكدسات التفاف ذات خطوة (`Strided`) وتمديد (`Dilated`).
- **الالتفاف العمقي القابل للفصل (`DepthwiseSeparableConv2d`) مقابل `Conv2d` القياسي:** التحقق الدقيق من خفض المعاملات وعمليات الضرب والجمع (`MACs`) بنسبة $\frac{1}{C_{\text{out}}} + \frac{1}{k^2}$ عند $k \in \{3, 5, 7\}$.
- **مقارنة معماريات `PyTorch` متعددة القنوات على أنماط مكانية منزاحة (`16x16`):** تدريب ومقارنة `PlainCNN` و**`ResNetPreActBlock`** (تطبيع وتفعيل قبل الالتفاف) و**`ConvNeXtBlock`** (`7x7` عمقي + `LayerNorm` + عنق زجاجة مقلوب `4x` مع `GELU` + وصلة متبقية) ضد خط أساس `FlatMLP` متقارب المعاملات، مع إثبات التفوق الساحق في الدقة وثبات الإزاحة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مهام الرؤية ببيانات متوسطة أو استدلال منخفض الكمون** | **`ConvNeXt` أو `ResNet` مع `GroupNorm/LayerNorm`** | اختر `Vision Transformer (ViT)` عند توافر نماذج أساس مدربة مسبقاً على ملايين الصور أو مهام متعددة الوسائط | بناء `MLP` مسطح للبيانات المكانية أو تكديس `PlainCNN` عميق بلا وصلات متبقية |
| **النشر على الأجهزة الطرفية (`Edge / Mobile`)** | **الالتفاف العمقي القابل للفصل (`Depthwise-Separable` / `MobileNet` / `ConvNeXt-Nano`)** | استخدم `Standard 3x3 Conv2d` في الطبقة الأولى (`Stem`) حيث $C_{\text{in}} = 3$ صغير بالفعل | استخدام مرشحات `7x7` كثيفة غير مقسمة بمجموعات مما يضاعف `MACs` عشرات المرات |
| **توسيع الحقل الاستقبالي دون خسارة الدقة المكانية** | **الالتفاف الممدّد (`Dilated Conv`) أو نوى عمقية كبيرة (`7x7`)** | استخدم `stride=2` عندما يكون تقليل الحجم المكاني وتكلفة الذاكرة مطلوباً | الإفراط المبكر في `MaxPool2d` مما يمحو التفاصيل الدقيقة للأنماط الصغيرة |

> **متى تتفوق الشبكة الالتفافية (`CNN`) على محوّل الرؤية (`Vision Transformer`)؟**
> 1. **عند محدودية بيانات التدريب (`Low-to-Medium Data`):** يمنح الالتفاف مشاركة أوزان وتكافؤاً مع الإزاحة من اليوم الأول، بينما يحتاج `ViT` إلى ملايين الصور أو تقطير معرفي لتعلّم الهندسة المكانية من الصفر.
> 2. **عند تعدد الدقّات المكانية (`Arbitrary Resolution`):** تعالج الشبكات الالتفافية الكاملة (`ConvNeXt`/`ResNet`) صوراً بأحجام متغيرة بتكلفة خطية $O(HW)$ دون الحاجة لإعادة استيفاء تضمينات المواضع أو تحمل تعقيد الانتباه التربيعي $O((HW)^2)$.
> 3. **في الاستدلال الطرفي والكمون الصارم (`Edge / Real-Time Latency`):** تحقق نوى `Depthwise-Separable` و`3x3 Conv` كفاءة عالية في الذاكرة وسرعة تنفيذ ممتازة على وحدات `GPU` و`NPU` المدمجة.
> 4. **متى ينتصر `ViT`؟** عند التوسع الضخم للبيانات والمعاملات، وفي النماذج متعددة الوسائط (`Vision-Language Models`) حيث توحّد رقعة الصورة (`Patch Token`) مع رموز النص في معمارية واحدة — وهو ما تتعمق فيه لاحقاً في [المسار 06 — الرؤية الحاسوبية](../../../06-computer-vision/README.md).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["Input (B, C, H, W)"] --> DW["7x7 Depthwise Conv<br/>groups = C"]
    DW --> LN["Channels-Last LayerNorm<br/>(B, H, W, C)"]
    LN --> PW1["1x1 Inverted Bottleneck<br/>C -> 4C + GELU"]
    PW1 --> PW2["1x1 Projection<br/>4C -> C * gamma"]
    X -- "Residual Skip (+ x)" --> ADD["Output (B, C, H, W)"]
    PW2 --> ADD
```

### 1. الالتفاف ثنائي البعد وحساب الأبعاد الخارجة

يُعرّف الالتفاف المتقاطع ثنائي البعد لقناة خرج $c_{\text{out}}$ بخطوة $s$ وحشو $p$ وتمديد $d$ بالصيغة:

$$(I * K)[c_{\text{out}}, y, x] = \sum_{c=0}^{C_{\text{in}}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} I[c, y\cdot s + u\cdot d - p, x\cdot s + v\cdot d - p]\cdot K[c_{\text{out}}, c, u, v]$$

ويُحسب البُعد المكاني الناتج بدقة من المعادلة:

$$H_{\text{out}} = \left\lfloor \frac{H + 2P - d(K - 1) - 1}{S} \right\rfloor + 1$$

### 2. معادلة تكرار الحقل الاستقبالي (`Receptive Field Recurrence`)

ينمو الحقل الاستقبالي $r_l$ والخطوة الفعالة المتراكمة $j_l$ من قيمتي البداية $r_0 = 1$ و$j_0 = 1$ وفق العلاقة الدقيقة:

$$r_l = r_{l-1} + (k_l - 1)\cdot d_l \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l$$

فعند تكديس ثلاث طبقات `3x3` بتمديدات $d \in \{1, 2, 4\}$ يقفز الحقل الاستقبالي إلى $1 + 2 + 4 + 8 = 15$ دون أي تقليص للحجم المكاني!

### 3. نسبة خفض العمليات والمعاملات في `Depthwise-Separable Conv2d`

بفصل الالتفاف المكاني لكل قناة (`groups=C_in`) عن الدمج القنوي عبر مرشح `1x1` (`Pointwise`) تنخفض كل من المعاملات وعمليات `MACs` بالنسبة المضبوطة:

$$\frac{\text{MACs}_{\text{DW-Sep}}}{\text{MACs}_{\text{Std}}} = \frac{H W \left(C_{\text{in}} k^2 + C_{\text{in}} C_{\text{out}}\right)}{H W \, C_{\text{in}} C_{\text{out}} k^2} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}$$

---

## 3. أعطال الشبكات الالتفافية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عدم تطابق الأبعاد في الوصلة المتبقية** | خطأ `RuntimeError` في الجمع `x + h` عند تغيّر القنوات أو `stride=2` | غياب إسقاط جانبي (`Projection Shortcut`) لمطابقة الشكل | تمرير `x` عبر `Conv2d(C_in, C_out, kernel_size=1, stride=s)` عند اختلاف الشكل |
| **2. استخدام `LayerNorm` مباشرة على `(B, C, H, W)`** | تطبيع خاطئ عبر الأبعاد المكانية أو خطأ شكل | `nn.LayerNorm(C)` يتوقع أن تكون القنوات في البُعد الأخير | قلب المحاور `permute(0, 2, 3, 1)` كما في `ConvNeXtBlock` أو استخدام `GroupNorm` |
| **3. حقل استقبالي أصغر من حجم الكائن** | دقة متواضعة رغم زيادة عدد القنوات | الاكتفاء بطبقات `3x3` قليلة بلا خطوات أو تمديد أو نوى `7x7` | حساب $r_l$ مسبقاً والتحقق منه عبر تدرج `Autograd` قبل التدريب |
| **4. تجاهل خاصية التكافؤ مع الإزاحة** | هبوط حاد في دقة التحقق عند تغير موضع النمط في الصورة | استخدام `Flatten -> Linear` مبكراً بدلاً من التجميع المكاني العالمي | إنهاء الشبكة الأساسية (`Backbone`) بتجميع مكاني عام (`amax` أو `AdaptiveAvgPool2d`) قبل الطبقة الخطية |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** مع إمكانية تفعيل `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: الخريطة الحرارية لدعم الحقل الاستقبالي عبر `Autograd`، ومقارنة `MACs` بين `Conv2d` و`Depthwise-Separable`، ومنحنيات دقة التحقق لمعماريات `PlainCNN` و`ResNetPreAct` و`ConvNeXt` ضد `FlatMLP`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/cnn_and_resnet_blocks.py --out /tmp/sdc_t03_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_cnn_architectures_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) — التوثيق الرسمي لمعاملات `stride` و`padding` و`dilation` و`groups` في `Conv2d`.
- [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — المرجع الأكاديمي المفتوح لحساب الأبعاد والحقل الاستقبالي والطبقات الالتفافية.
- [He et al. — Deep Residual Learning for Image Recognition (ResNet)](https://arxiv.org/abs/1512.03385) — الورقة التأسيسية للوصلات المتبقية وحل مشكلة تدهور الشبكات العميقة.
- [Liu et al. — A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) — تحديث معمارية `ResNet` بنوى `7x7` عمقية و`LayerNorm` وعنق زجاجة مقلوب لمنافسة المحولات.
- [Howard et al. — MobileNets (Depthwise Separable Convolutions)](https://arxiv.org/abs/1704.04861) — تحليل خفض العمليات والمعاملات عبر الالتفاف العمقي القابل للفصل.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — But What Is a Convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) *(EN — الحدس البصري والرياضي لعملية الالتفاف وتطبيق المرشحات)*.
- [StatQuest — Image Classification with CNNs](https://www.youtube.com/watch?v=HGwBXDKFk9I) *(EN — بنية الشبكات الالتفافية وخرائط الميزات والتجميع المكاني)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — محاضرات ستانفورد الكاملة في معماريات `CNN` و`ResNet`)*.

---

[المحطة السابقة: التنظيم والتطبيع](../06-regularization-and-normalization/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md)
