[المحطة السابقة: استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مقاييس التقييم في الرؤية الحاسوبية](../05-vision-evaluation-metrics/README.md)

---

# المحطة 04 — `Image classification basics` | أساسيات تصنيف الصور

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/04-image-classification-basics/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` مع قابلية تشغيل كامل على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` هرم الميزات متعدد المقاييس واختصارات الخلفية `Clever Hans` واشتقاق `Grad-CAM` + `55 د` مختبر `torchvision.models` و`PyTorch` و`cv2` + `40 د` تحدي المتعلّم `# TODO` لبناء مدقق نسبة الكتلة الأمامية عبر `Grad-CAM` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 03 — استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/shape_classifier_basics.py`](examples/shape_classifier_basics.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_image_classification_checkpoint.py`](tests/test_image_classification_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

أكبر فخّ يقع فيه مهندسو تصنيف الصور في الإنتاج ليس ضعف سعة الشبكة، بل **التعلّم الاختصاري (`Shortcut Learning` أو ظاهرة `Clever Hans`)**: قد تحقّق شبكة التفافية دقة تحقق `99%` على بيانات المختبر لأن الكاميرا تضع علامة لونية في الزاوية أو لأن كل مصنع يستخدم خلفية إضاءة مختلفة، ثم تنهار الدقة فجأةً إلى أقل من `40%` فور نقل الكاميرا إلى خط إنتاج جديد! في الوقت نفسه يتطلب اختيار هيكل الاستخلاص (`Backbone`) فهماً كمياً لتدرّج الخرائط المكانية عبر الخطوات الهرمية (`stride 4` و`8` و`16` و`32`) وموازنة عدد المعاملات والعمليات الحسابية (`MACs`/`FLOPs`) مع زمن الاستدلال الفعلي.

تبني هذه المحطة نظام تصنيف صور حقيقي عبر **`torchvision.models`** و**`torch`** و**`cv2`** و**`numpy`** و**`matplotlib`**:
- **فحص هرم الميزات متعدد المقاييس عبر `torchvision.models` (`weights=None` محلياً):** ربط خطّافات أمامية (`Forward Hooks`) على **`resnet18`** و**`mobilenet_v3_small`** و**`convnext_tiny`** لرصد أبعاد خرائط الميزات عند الخطوات المكانية `stride 4` و`8` و`16` و`32`، وحساب عدد المعاملات والعمليات التحليلية (`MACs`/`FLOPs` مع احتساب مجموعات الالتفاف العمقي `groups` بدقة) وقياس زمن الاستدلال على `CPU`.
- **تجربة اختصار الخلفية المضبوطة (`Clever Hans Controlled Experiment`):** تدريب شبكتين التفافيتين حقيقيتين في `PyTorch` (`CompactInspectionCNN`) على صور فحص صناعي ملونة `48×48 RGB` لثلاث قطع ميكانيكية (`gear_ring` و`bracket_cross` و`bolt_diamond`)؛ الأولى تدرّب على بيانات مرتبطة بعلامة زاوية لونية فتنهار عند تبديل العلامة أو إزالتها في الاختبار المزاح (`Test Shift`)، بينما تدرّب الثانية على خلفيات وعلامات عشوائية فتحافظ على تعميم صلب يتجاوز `88%` في الحالتين.
- **تطبيق `Grad-CAM` الحقيقي عبر خطّافات التدرج (`Forward & Backward Hooks`):** اشتقاق خرائط الأهمية التدرجية للفئة المستهدفة وقياس **نسبة كتلة الإسناد الأمامية مقابل الزاوية (`Foreground vs Corner Attribution Mass Ratio`)** لكشف النموذج الاختصاري رياضياً قبل وصوله إلى الإنتاج.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تصنيف صور إنتاجي على `GPU` أو خادم سحابي** | **`ConvNeXt-Tiny` / `ConvNeXt-Small` بأوزان مدرّبة مسبقاً (`weights="DEFAULT"`) مع تجميد تدريجي** | استخدم **`DINOv2` / `SigLIP`** إذا أردت تمثيلات دلالية عابرة للمجالات أو بحث تشابه بجانب التصنيف | تدريب شبكة ضخمة من الصفر (`weights=None`) على بيانات صغيرة (`< 50k` صورة) في الإنتاج |
| **نشر طرفي سريع (`Edge` / `CPU` / هاتف)** | **`MobileNetV3-Small` أو `ConvNeXt-Pico` / `FastViT` مع تصدير `ONNX` وتكميم `INT8`** | استخدم **`ResNet-18`** كخط أساس مرجعي سريع التشخيص عند التوافق مع مسرّعات قديمة | اختيار هيكل بناءً على عدد المعاملات وحده دون قياس `FLOPs` وزمن الاستدلال الحقيقي |
| **التحقق من غياب الاختصارات قبل الإطلاق** | **تدقيق `Grad-CAM` على مجموعة تحقق مزاحة الخلفية + عشوائية الخلفية أثناء التكثير** | استخدم **`Integrated Gradients`** أو **`Occlusion Sensitivity`** عند الحاجة لتفسيرات أدق على مستوى البكسل | الاكتفاء بدقة التحقق داخل التوزيع (`ID Val Acc`) مع تجاهل اختبار الانزياح الميداني |

> **متى لا تعتمد على `Grad-CAM` وحده؟**
> يلتقط **`Grad-CAM`** أين تنظر الطبقة الالتفافية الأخيرة بدقة مكانية خشنة (مثلاً `12×12` أو `7×7`)، لكنه **لا يُثبت السببية الكاملة** ولا يكفي وحده لضمان السلامة في التشخيص الطبي أو القيادة الذاتية؛ يجب دائماً إقرانه باختبارات تدخلية مضادة (`Counterfactual / Shifted-Background Tests`) تتحقق فعلياً من ثبات التنبؤ عند إزالة العلامات أو تغيير الخلفية.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["صورة RGB صناعية 48x48"] --> CNN["شبكة التفافية PyTorch<br/>خرائط ميزات هرمية حتى الطبقة الأخيرة"]
    CNN --> LOGITS["درجات خام Logits<br/>Softmax وخسارة Cross-Entropy"]
    CNN --> FWD["خطاف أمامي Forward Hook<br/>استخراج التفعيلات A^k"]
    LOGITS --> BWD["خطاف خلفي Backward Hook<br/>تدرجات الفئة d y^c / d A^k"]
    FWD --> GCAM["خريطة Grad-CAM<br/>نسبة كتلة الأمامية مقابل الزاوية"]
    BWD --> GCAM
```

### 1. استقرار خسارة `Cross-Entropy` مع `Log-Sum-Exp`

للمخرجات الخام $\mathbf{z} \in \mathbb{R}^C$ وفئة الحقيقة الأرضية $y$، تُحسب الخسارة باستقرار عددي يمنع الطفح الأسّي بطرح $m = \max_j z_j$:

$$\mathcal{L}_{\text{CE}}(\mathbf{z}, y) = -\log \frac{\exp(z_y - m)}{\sum_{j=1}^{C} \exp(z_j - m)} = -(z_y - m) + \log \sum_{j=1}^{C} \exp(z_j - m)$$

### 2. تكلفة العمليات التحليلية في الالتفاف ذي المجموعات (`Grouped Conv2d MACs`)

تفسّر هذه الصيغة سبب تفوّق **`MobileNetV3`** و**`ConvNeXt`** حسابياً عبر الالتفاف العمقي (`groups = C_in`):

$$\text{MACs} = H_{\text{out}} \cdot W_{\text{out}} \cdot C_{\text{out}} \cdot \left(\frac{C_{\text{in}}}{g}\right) \cdot k_h \cdot k_w, \qquad \text{FLOPs} \approx 2 \cdot \text{MACs}$$

### 3. اشتقاق خريطة الإسناد التدرجي (`Grad-CAM`) ونسبة الكتلة الأمامية

بفرض أن $A^k \in \mathbb{R}^{H' \times W'}$ هي القناة $k$ من خرائط التفعيل في آخر طبقة التفافية، وأن $y^c$ هي الدرجة الخام (`Logit`) للفئة $c$ قبل `Softmax`، نجمع التدرجات مكانياً للحصول على وزن أهمية كل قناة $\alpha_k^c$ ثم نركّب الخريطة الموجبة:

$$\alpha_k^c = \frac{1}{Z}\sum_{i=1}^{H'}\sum_{j=1}^{W'} \frac{\partial y^c}{\partial A^k_{i,j}}, \qquad L^c_{\text{Grad-CAM}} = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c A^k\right)$$

بعد تكبير $L^c_{\text{Grad-CAM}}$ خطياً إلى أبعاد الصورة وتطبيعها ضمن $[0, 1]$، نحسب **نسبة الكتلة الأمامية** لقناع الجسم $M_{\text{fg}}$ (وبالمثل لقناع الزاوية $M_{\text{corner}}$):

$$R_{\text{fg}} = \frac{\sum_{y,x} L^c(y, x)\, M_{\text{fg}}(y, x)}{\sum_{y,x} L^c(y, x) + \varepsilon}$$

إذا قفزت نسبة كتلة الزاوية $R_{\text{corner}}$ وتراجعت $R_{\text{fg}}$، فذلك دليل كمّي قاطع على تعلّم اختصار خلفي (`Clever Hans`).

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختصار الخلفية (`Clever Hans`)** | دقة تحقق `98%` داخل المختبر تنهار إلى `< 45%` في موقع عميل جديد | ارتباط عرضي بين الفئة وعلامة زاوية أو إضاءة كاميرا أو شعار مختبر | عشوائية الخلفية والتكثير اللوني + فحص إلزامي لخريطة `Grad-CAM` واختبار انزياح مضاد |
| **2. استخدام `Softmax` قبل اشتقاق `Grad-CAM`** | تلاشي التدرجات (`Vanishing Gradients`) وخرائط إسناد ضعيفة أو صامتة | تشبّع احتمالات `Softmax` القريبة من `1.0` يقتل المشتقة | اشتقاق `Grad-CAM` دائماً من الدرجة الخام `logit[0, c]` قبل `Softmax` |
| **3. نسيان إزالة خطّافات `PyTorch Hooks`** | تسرب ذاكرة متراكم وتباطؤ مضطرد مع كل دفعة تدريب أو استدلال | بقاء إشارات التفعيلات والتدرجات مرتبطة بالشبكة بعد انتهاء الدالة | إزالة الخطّافات دائماً داخل كتلة `try ... finally: hook.remove()` |
| **4. الخلط بين عدد المعاملات وزمن الاستدلال** | نموذج بعدد معاملات أقل يعمل أبطأ من المتوقع على المعالج | تجاهل كثافة الوصول للذاكرة والعمليات في الطبقات عالية الدقة (`stride 4`) | قياس `MACs`/`FLOPs` وزمن الاستدلال الفعلي تحت `torch.inference_mode()` على عتاد الهدف |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة؛ وفي بيئة Colab GPU يمكنك تجربة تفعيل أوزان `weights="DEFAULT"` للمقارنة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مقارنة هياكل `torchvision`، وخريطة `Grad-CAM` التي تفضح تركيز النموذج الاختصاري على الزاوية مقارنةً بالنموذج المتين، ومنحنيات الانهيار تحت الانزياح، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/shape_classifier_basics.py --out /tmp/sdc_t06_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_image_classification_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Torchvision Official Docs — Classification Models (`ResNet` / `MobileNetV3` / `ConvNeXt`)](https://docs.pytorch.org/vision/stable/models.html) — التوثيق الرسمي لهياكل التصنيف الحديثة وواجهة الأوزان في `torchvision`.
- [Selvaraju et al. — Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391) — الورقة المرجعية لاشتقاق خرائط `Grad-CAM` عبر تدرجات آخر طبقة التفافية.
- [Geirhos et al. — Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780) — المرجع الأساسي لتشخيص ظاهرة `Clever Hans` وانهيار التعميم خارج التوزيع.
- [Liu et al. — A ConvNet for the 2020s (`ConvNeXt`)](https://arxiv.org/abs/2201.03545) — تحديث معماريات الشبكات الالتفافية بنوى `7×7` عمقية وتطبيع طبقي لتنافس المحولات البصرية.
- [PyTorch Tutorials — Training a Classifier](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) — الدليل الرسمي لبناء حلقة تدريب وتقييم مصنّف صور متعدد الفئات في `PyTorch`.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Neural Networks Part 8: Image Classification with CNNs](https://www.youtube.com/watch?v=HGwBXDKFk9I) *(EN — شرح بصري منظم لطريقة عمل الطبقات الالتفافية والتجميع وتصنيف الصور)*.
- [Deshraj Yadav — Grad-CAM](https://www.youtube.com/watch?v=COjUB9Izk6E) *(EN — عرض مباشر من أحد مؤلفي ورقة Grad-CAM لتفسير قرارات الشبكات الالتفافية وكشف الاختصارات)*.

---

[المحطة السابقة: استخراج الميزات وتكثير البيانات](../03-feature-extraction-and-augmentation/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مقاييس التقييم في الرؤية الحاسوبية](../05-vision-evaluation-metrics/README.md)
