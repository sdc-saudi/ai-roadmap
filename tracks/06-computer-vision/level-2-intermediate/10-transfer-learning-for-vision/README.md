[المحطة السابقة: التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-object-detection-tracking-prototype/README.md) · [المحطة التالية: محولات الرؤية](../../level-3-advanced/11-vision-transformers/README.md)

---

# المحطة 10 — `Transfer learning for vision` | نقل التعلّم في الرؤية الحاسوبية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/10-transfer-learning-for-vision/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل `HF_HUB_OFFLINE=1`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` تحليل فخ إحصاءات `BatchNorm` ومعدلات التعلّم التفاضلية واستيفاء تضمينات الموضع ثنائي الأبعاد في `ViT` + `65 د` مختبر نقل التعلّم ثنائي المرحلة وتكثير `MixUp`/`CutMix` ومعايرة `TTA` وتغيير دقة `ViT` مقابل `ConvNeXt` + `35 د` تحدي المتعلّم `# TODO` لبناء مُنشئ مجموعات المعاملات التفاضلية مع قفل `BatchNorm` + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 09 — التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_transfer_learning.py`](examples/vision_transfer_learning.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_vision_transfer_checkpoint.py`](tests/test_vision_transfer_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

عند تكييف شبكة رؤية مدرّبة مسبقاً على بيانات هدف صغيرة جداً (`6` صور لكل فئة بدفعات صغيرة `batch_size=4`) يرتكب كثير من المهندسين خطأً صامتاً يدمّر الدقة حتى بعد تجميد جميع أوزان الشبكة الأساسية (`requires_grad = False`): استدعاء `model.train()` يترك طبقات **`BatchNorm2d`** في وضع التدريب، فتُطبّع الميزات بإحصاءات دفعة صغيرة مضطربة وتستبدل المتوسطات والتباينات التراكمية (`running_mean` و`running_var`) بانحراف يتجاوز `0.50`، مما يفسد التعميم عند الانتقال إلى `model.eval()`!

تعالج هذه المحطة هندسة نقل التعلّم البصري الحديثة عملياً دون أي اتصال بالشبكة باستخدام **`torch`** و**`torchvision.models` (`resnet18` و`convnext_tiny` بوضع `weights=None` محلياً)** و**`torchvision.transforms.v2` (`MixUp` و`CutMix`)** و**`transformers` (`ViTConfig` و`ViTForImageClassification` محلياً)** و**`numpy`** و**`matplotlib`**:
- **نقل التعلّم ثنائي المرحلة وفخ تجميد `BatchNorm`:** إثبات تدهور الدقة عند ترك `BatchNorm2d` مفتوحة في `model.train()` على دفعات صغيرة متغيرة الإضاءة، مقابل قفلها الصارم في `.eval()` (`0.0` انحراف إحصائي) خلال **المرحلة الأولى (`Linear Probe`)** ثم فك تجميد الكتلة العليا في **المرحلة الثانية بمعدل تعلّم تفاضلي في `AdamW`** ($\eta_{\text{backbone}} = 0.1\,\eta_{\text{head}}$) لبلوغ دقة تحقق تتجاوز `85%`.
- **خسارة الأهداف الناعمة (`MixUp` و`CutMix`) ومعايرة تكثير وقت الاختبار (`TTA`):** تطبيق `torchvision.transforms.v2.MixUp` و`CutMix` مع الإنتروبيا المتقاطعة الناعمة، ودمج توقعات `4` مشاهد في وقت الاختبار (`TTA`) لرفع المتانة أمام الضوضاء وخفض خطأ المعايرة المتوقع (`ECE`).
- **جسر محولات الرؤية (`ViT`) مقابل الشبكات الهرمية (`Swin` / `ConvNeXt`):** فحص جذع التقطيع إلى رقع `Conv2d(3, D, P, stride=P)` في `ViTForImageClassification`، وتنفيذ **الاستيفاء التكعيبي ثنائي الأبعاد لتضمينات الموضع (`2D Bicubic Positional Embedding Interpolation`)** لرفع دقة الإدخال من `32×32` (`17` رمزاً) إلى `64×64` (`65` رمزاً) دون أي انهيار أبعاد، ومقارنة الانفجار التربيعي للانتباه الشامل $O((HW/P^2)^2)$ مقابل الكلفة الخطية للنوافذ الهرمية (`49×` أوفر عند `224×224`)!

### مصفوفة القرار الهندسي (أواخر 2026): استراتيجيات نقل التعلّم البصري

| حجم بيانات المجال الهدف | الاستراتيجية الافتراضية الموصى بها (2026) | حالة طبقات التطبيع (`BN` / `LN`) | ما يجب تجنبه قطعياً |
| :--- | :--- | :--- | :--- |
| **صغير جداً (`< 100` صورة/فئة)** | **مسبار خطي (`Stage-1`) ثم فك تجميد جزئي بمعدل تفاضلي `0.1×` أو `LoRA` مع `MixUp`/`CutMix`** | **إجبار جميع طبقات `BatchNorm2d` المجمدة على `.eval()`** | فك تجميد الشبكة كاملة من الحقبة الأولى بمعدل تعلّم موحد مرتفع |
| **متوسط (`500 – 10,000` صورة/فئة)** | ضبط كامل متدرج لشبكة تأسيسية (`DINOv2` أو `SigLIP 2` أو `ConvNeXt-V2`) مع تضاؤل جيبي `CosineAnnealingLR` | `LayerNorm` طبيعية في `ViT`/`ConvNeXt` أو `SyncBatchNorm` لدفعات كبيرة | تجاهل إحصاءات التطبيع اللوني (`mean/std`) الأصلية للشبكة الأساسية |
| **صور عالية الدقة للكشف والتجزئة (`>= 1024px`)** | **شبكة هرمية ذات نوافذ محلية (`Swin` أو `ConvNeXt`) أو `ViTDet` بنافذة محلية** | `LayerNorm` خالية من الاعتماد على حجم الدفعة | تمرير صور عالية الدقة مباشرة لانتباه `ViT` شامل دون استيفاء موضع ثنائي الأبعاد |

> **متى لا تفك تجميد الشبكة الأساسية (`Backbone Unfreezing`) أصلاً؟**
> إذا كان لديك أقل من `10–15` صورة لكل فئة في مجال قريب من الصور الطبيعية، فإن فك تجميد ملايين المعاملات حتى بمعدل تعلّم صغير يؤدي إلى حفظ الضوضاء وتدمير التمثيل المسبق؛ اكتفِ حينها باستخلاص تمثيلات مجمدة من نموذج تأسيسي قوي (`DINOv2` أو `SigLIP`) وتدريب مصنّف خطي منتظم (`L2 LogisticRegression` أو رأس خطي مع `MixUp`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    SRC["شبكة أساسية مدربة مسبقاً"] --> S1["المرحلة 1: مسبار خطي<br/>تجميد الأوزان وقفل BatchNorm في وضع eval"]
    S1 --> S2["المرحلة 2: فك الكتلة العليا<br/>AdamW بمعدل تفاضلي 0.1x ومزج MixUp أو CutMix"]
    S2 --> TTA["استدلال وقت الاختبار TTA<br/>متوسط احتمالات 4 مشاهد لخفض ECE"]
    VIT["محول الرؤية ViT بدقة 32x32<br/>16 رقعة + رمز CLS"] --> POS["استيفاء تكعيبي ثنائي الأبعاد<br/>ترقية التضمين الموضعي إلى 64x64 بعدد 64 رقعة"]
```

### 1. معدلات التعلّم التفاضلية وخسارة المزج الناعم (`MixUp` / `CutMix`)

لتجنب تدمير ميزات الشبكة الأساسية بتدرجات رأس التصنيف المهيأ عشوائياً، نقسّم المعاملات في المرحلة الثانية إلى مجموعتين بمعدلات تعلّم متدرجة ($\eta_{\text{backbone}} = \alpha\,\eta_{\text{head}}$ مع $\alpha = 0.1$)، وندرّب على تركيب محدب للأمثلة والوسوم الناعمة $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1 - \lambda)\mathbf{y}_j$ حيث $\lambda \sim \text{Beta}(\beta, \beta)$:

$$\mathcal{L}_{\text{Soft-CE}}(\mathbf{z}, \tilde{\mathbf{y}}) = -\sum_{c=1}^{C} \tilde{y}_c \log \frac{\exp(z_c)}{\sum_{k=1}^{C}\exp(z_k)}$$

### 2. استيفاء الموضع ثنائي الأبعاد والتعقيد التربيعي في `ViT`

يقسّم جذع `ViT` صورة بأبعاد $H \times W$ عبر التفاف خطوة غير متداخلة بحجم رقعة $P \times P$ إلى $N = \frac{HW}{P^2}$ رمزاً؛ وعند تغيير الدقة إلى $H' \times W'$ نفصل رمز `[CLS]` ونعيد تشكيل تضمينات الرقع إلى شبكة مكانية $\mathbf{E}_{\text{grid}} \in \mathbb{R}^{D \times \frac{H}{P} \times \frac{W}{P}}$ لتطبيق الاستيفاء التكعيبي ثنائي الأبعاد قبل حساب الانتباه الذاتي:

$$N = \frac{H W}{P^2}, \qquad \mathcal{C}_{\text{Global-ViT}} = \mathcal{O}\!\left(N^2 D\right) = \mathcal{O}\!\left(\frac{H^2 W^2}{P^4} D\right), \qquad \mathcal{C}_{\text{Windowed}} = \mathcal{O}\!\left(N M^2 D\right)$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار دقة التحقق رغم تجميد الشبكة الأساسية** | دقة تدريب عالية وانهيار مفاجئ فور استدعاء `model.eval()` | ترك طبقات `BatchNorm2d` المجمدة في وضع `.train()` على دفعات صغيرة (`batch_size=4`) | استدعاء `lock_frozen_batchnorm_eval(model)` بعد كل `model.train()` لتثبيت الإحصاءات التراكمية |
| **2. النسيان الكارثي في الحقبة الأولى (`Catastrophic Forgetting`)** | هبوط أداء النموذج المسبق إلى مستوى التدريب العشوائي من الصفر | فك تجميد كامل الشبكة مع رأس عشوائي جديد بمعدل تعلّم كبير واحد | تطبيق النقل ثنائي المرحلة: تدريب الرأس أولاً ثم فك الكتل العليا بمعدل تفاضلي `0.1 * lr_head` |
| **3. انهيار أبعاد `RuntimeError` عند رفع دقة صورة `ViT`** | فشل جمع `patch_embeddings` (`65` رمزاً) مع `position_embeddings` (`17` رمزاً) | ارتباط طول متجه الموضع الثابت بعدد الرقع عند دقة التدريب الأصلية | تطبيق الاستيفاء التكعيبي ثنائي الأبعاد على شبكة الرقع المكانية مع عزل رمز `[CLS]` (`interpolate_pos_encoding=True`) |
| **4. ثقة مفرطة خاطئة على الصور المشوشة** | ارتفاع `ECE` وإصدار احتمالات `> 0.95` لتنبؤات خاطئة | التدريب بأهداف صلبة `One-Hot` على بيانات صغيرة والاستدلال من منظر واحد | دمج `MixUp`/`CutMix` أثناء الضبط الدقيق مع متوسط احتمالات `TTA` متعدد المشاهد عند الاستدلال |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: منحنيات التحقق التي تقارن التدريب من الصفر وفخ `BatchNorm` غير المقفلة ضد النقل ثنائي المرحلة بمعدل تعلّم تفاضلي، ومقارنة الدقة ومعايرة `ECE` قبل `MixUp/CutMix + TTA` وبعده، ومنحنى الكلفة التربيعية لرموز `ViT` مقابل الكلفة الخطية للنوافذ الهرمية، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (بوضع غير متصل بالكامل):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/vision_transfer_learning.py --out /tmp/sdc_t06_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vision_transfer_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [PyTorch Official Tutorial — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — الدليل الرسمي لتجميد الشبكات البصرية وضبطها الدقيق في `PyTorch`.
- [Hugging Face `timm` — PyTorch Image Models Documentation](https://huggingface.co/docs/timm/index) — المكتبة القياسية لاستخدام وضبط مئات الشبكات البصرية التأسيسية.
- [Dosovitskiy et al. — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (`ViT`)](https://arxiv.org/abs/2010.11929) — الورقة المؤسسة لمحولات الرؤية واستيفاء تضمينات الموضع ثنائي الأبعاد عند الضبط بدقة أعلى.
- [Liu et al. — A ConvNet for the 2020s (`ConvNeXt`)](https://arxiv.org/abs/2201.03545) — تحديث الشبكات الالتفافية الهرمية بطبقات `LayerNorm` ومرشحات `7×7` لمنافسة محولات الرؤية بكلفة خطية.
- [Torchvision Official Docs — `torchvision.transforms.v2.MixUp`](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.MixUp.html) — التوثيق الرسمي لتكثير البيانات بالأهداف الناعمة في `transforms.v2`.
- [Yun et al. — CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features](https://arxiv.org/abs/1905.04899) — المرجع العلمي لمزج الرقع المكانية مع تناسب المساحة في الوسوم الناعمة.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building makemore Part 3: Activations & Gradients and BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) *(EN — تشريح عملي دقيق لإحصاءات التتبع التراكمية في BatchNorm وأعطالها الصامتة بين التدريب والاستدلال)*.
- [Yannic Kilcher — An Image is Worth 16x16 Words: Vision Transformer (`ViT`) Paper Explained](https://www.youtube.com/watch?v=TrdevFK_am4) *(EN — شرح معماري شامل لتقطيع الرقع وتضمينات الموضع والضبط الدقيق بدقات أعلى في ViT)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — محاضرات ستانفورد الحديثة في استراتيجيات نقل التعلّم والنماذج التأسيسية البصرية)*.

---

[المحطة السابقة: التعرف الضوئي على النصوص ورؤية المستندات](../09-ocr-and-document-vision/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتوسط](../project-object-detection-tracking-prototype/README.md) · [المحطة التالية: محولات الرؤية](../../level-3-advanced/11-vision-transformers/README.md)
