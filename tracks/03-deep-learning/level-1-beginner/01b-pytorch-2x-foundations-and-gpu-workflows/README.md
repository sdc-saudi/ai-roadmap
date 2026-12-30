[المحطة السابقة: الموترات والتفاضل التلقائي](../01-tensors-and-autodiff/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md)

---

# المحطة 01b — `PyTorch 2.x foundations & GPU workflows` | أساسيات PyTorch 2.x وتدفقات GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01b-pytorch-2x-foundations-and-gpu-workflows/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` هندسة `nn.Module` وبصمة الذاكرة و`SafeTensors` + `45 د` مختبر `Parameter/Buffer` و`DataLoader` و`inference_mode` + `30 د` تحدي المتعلّم `# TODO` لبناء حافظة وزن آمنة + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 01 — الموترات والتفاضل التلقائي](../01-tensors-and-autodiff/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/pytorch2_foundations.py`](examples/pytorch2_foundations.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_pytorch2_foundations_checkpoint.py`](tests/test_pytorch2_foundations_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفصل بين كتابة معادلة `Autograd` في دفتر تجارب وبين بناء خط تدريب واستدلال موثوق في `PyTorch 2.x` جسر هندسي حاسم يقع فيه معظم المبتدئين: إسناد موتر عادي كخاصية داخل `nn.Module` يجعله يغيب عن `state_dict()` ويبقى عالقاً على `CPU` عند استدعاء `.to(device)`، ونسيان `model.eval()` يترك `Dropout` عشوائياً ويُفسد إحصاءات `BatchNorm` أثناء التقييم، بينما يفتح تحميل نقاط الحفظ بصيغة `pickle` (`torch.load(weights_only=False)`) ثغرة تنفيذ أوامر عشوائية (`RCE`) في بيئات الإنتاج.

تبني هذه المحطة الجسر الهندسي الحديث لإطار **`PyTorch 2.x`** وتتحقق رقمياً من خمس ركائز إنتاجية:
- **انضباط `nn.Parameter` و`register_buffer`:** إثبات عملي أن الموتر العادي (`self.plain_attr`) لا ينتقل مع `.to()` ولا يظهر في `state_dict()`، بينما يتبع `nn.Parameter` المحسّن والتدرجات، وينتقل `register_buffer` مع النموذج ويُحفظ دون تدرجات.
- **حتمية `Dataset` و`DataLoader`:** بناء مجموعة بيانات مخصّصة مع `torch.Generator` ودالة `worker_init_fn` لإثبات تطابق ترتيب الدفعات بتّاً ببت (`torch.equal`) عبر تشغيلين مستقلين.
- **الفارق الكمي بين `model.train()` و`model.eval()` و`torch.inference_mode()`:** قياس تباين مخرجات `Dropout` وتغيّر `BatchNorm.running_mean` في وضع التدريب، مقابل صفرية التباين وتجميد الإحصاءات وتفعيل `is_inference() == True` في `torch.inference_mode()`.
- **حفظ الأوزان الخالي من `Pickle` عبر `safetensors.torch`:** حفظ وإعادة تحميل أوزان النموذج مع مطابقة بتّية تامة (`torch.equal`) وتوليد بصمة `SHA-256` موثّقة (`CheckpointManifest`)، مقارنةً بمخاطر `pickle` الأمنية.
- **سير عمل مستقل عن العتاد (`Device-Agnostic`) وجاهزية `torch.compile`:** اختيار المسرّع (`cuda` / `mps` / `cpu`) مع عقد `pin_memory` و`non_blocking` ومعاينة `torch.amp.autocast(bfloat16)` وقائمة فحص فواصل الرسم البياني (`Graph Breaks`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تخزين الأوزان ونشر النماذج** | **`safetensors.torch.save_file` / `load_file` مع بصمة `SHA-256`** | استخدم `torch.save` مع `torch.load(..., weights_only=True)` فقط عند الحاجة لتخزين حالة المحسّن داخل تدريب داخلي معزول | استدعاء `torch.load(path, weights_only=False)` على ملفات خارجية (خطر `RCE` عبر `pickle`) |
| **وضع التقييم والاستدلال الإنتاجي** | **`model.eval()` مدمجاً مع `with torch.inference_mode():`** | استخدم `torch.no_grad()` فقط إذا احتجت تعديل الموتر الناتج لاحقاً داخل سياق يتتبع `Autograd` | تشغيل التقييم تحت `model.train()` أو الاعتماد على `no_grad()` وحده مع إبقاء `Dropout` فعّالاً |
| **تغذية البيانات إلى `GPU`** | **`DataLoader(..., pin_memory=(device.type=="cuda"))` + `.to(device, non_blocking=True)`** | أبقِ `num_workers=0` و`pin_memory=False` في اختبارات `CPU` الوحدوية السريعة | تفعيل `pin_memory=True` على بيئة `CPU` فقط أو إهمال `Generator` عند طلب قابلية إعادة الإنتاج |
| **تسريع التنفيذ في `PyTorch 2.x`** | **ابدأ بوضع `Eager` نظيف وتحقق من الاختبارات ثم فعّل `torch.compile` على `GPU` بحلقات طويلة** | استخدم `torch.compile(model, fullgraph=True)` في المعماريات الثابتة الأبعاد لتعظيم دمج النوى (`Kernel Fusion`) | تشغيل `torch.compile` في اختبارات `CI` القصيرة أو مع كود مليء بفواصل الرسم البياني |

> **متى لا تستخدم `torch.compile`؟**
> يستهلك `torch.compile` زمن ترجمة أولي (`Compilation Warmup`) لبناء نوى `TorchInductor` المدمجة؛ لذلك **لا تستخدمه** في اختبارات الوحدات السريعة على `CPU` (حيث يفوق زمن الترجمة زمن التنفيذ أضعافاً)، ولا على نماذج تغيّر أشكال مدخلاتها عشوائياً في كل خطوة دون `dynamic=True` مما يفرض إعادة ترجمة متكررة، ولا على شيفرات مملوءة بعمليات كسر الرسم البياني (`Graph Breaks`) مثل استدعاء `.item()` أو `.numpy()` أو تفرّع شرطي يعتمد على قيم الموترات داخل `forward()`. ثبّت صحة النموذج بوضع `Eager` أولاً، ثم قِس المكسب الفعلي بعد الإحماء (`Warmup`)!

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DS["Dataset + Seeded Generator<br/>worker_init_fn"] --> DL["DataLoader<br/>pin_memory عند CUDA"]
    DL --> DEV["select_device + non_blocking<br/>cuda / mps / cpu"]
    DEV --> MOD["nn.Module<br/>Parameter + register_buffer"]
    MOD --> MODE["train() مقابل eval() + inference_mode()"]
    MODE --> SAFE["SafeTensors + SHA-256<br/>حفظ آمن خالٍ من Pickle"]
```

### 1. حساب بصمة الذاكرة لتدريب النماذج (`Weights` و`Gradients` و`AdamW`)

لأي نموذج يحتوي على $P$ معاملاً قابلاً للتدريب، تُحسب بصمة الذاكرة الأساسية بالبايتات كحاصل ضرب عدد المعاملات في بايتات كل حالة:

$$M_{\text{FP32}} = P \cdot \left(\underbrace{4}_{\text{weights}} + \underbrace{4}_{\text{grads}} + \underbrace{4 + 4}_{\text{AdamW } m, v}\right) = 16 P \text{ bytes}$$

أما في التدريب بالدقة المختلطة (`BF16 AMP`) فتُحفظ نسخة أوزان رئيسية `FP32` (`4B`) مع نسخة عمل `BF16` (`2B`) وتدرجات `BF16` (`2B`) وحالات `AdamW` بدقة `FP32` (`8B`):

$$M_{\text{AMP}} = P \cdot (4 + 2 + 2 + 8) = 16 P \text{ bytes}$$

أي أن نموذجاً بحجم $P = 10^9$ معامل يستهلك قرابة `14.9 GiB` لحالات النموذج والمحسّن وحدها قبل احتساب **ذاكرة التفعيلات (`Activations`)** التي تتناسب طردياً مع حجم الدفعة $B$ وطول التسلسل $L$!

### 2. إنتاجية `DataLoader` وتوازن حجم الدفعة

عند تدريب مجموعة بيانات بحجم $N$ عينة بحجم دفعة $B$ وزمن خطوة $t_{\text{step}}$، يساوي عدد الخطوات لكل حقبة (`Epoch`) وإنتاجية العينات في الثانية:

$$S_{\text{epoch}} = \left\lceil \frac{N}{B} \right\rceil, \qquad \text{Throughput} = \frac{B}{t_{\text{load}} + t_{\text{compute}}}$$

وعندما يتفوق زمن التحميل $t_{\text{load}}$ على زمن الحساب $t_{\text{compute}}$ تتجوع بطاقة `GPU`؛ وهنا يقلّص تفعيل `pin_memory=True` مع نقل غير محجوب `non_blocking=True` تداخل النقل مع الحساب.

---

## 3. أعطال `PyTorch 2.x` الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. خاصية موتر غير مسجّلة في `nn.Module`** | `RuntimeError: expected all tensors to be on the same device` عند النقل إلى `GPU` | كتابة `self.mask = torch.ones(...)` بدلاً من `register_buffer` | تسجيل الموترات غير القابلة للتدريب عبر `self.register_buffer("mask", ...)` |
| **2. نسيان `model.eval()` أثناء الاستدلال** | تذبذب التوقّعات لنفس المدخل وتدهور دقة التقييم فجأة | بقاء `Dropout` نشطاً وتحديث `BatchNorm.running_mean` على دفعة الاختبار | تغليف الاستدلال دائماً بوضع `model.eval()` و`with torch.inference_mode():` |
| **3. الاعتماد على ملفات `Pickle` غير الموثوقة** | مخاطر تنفيذ كود خبيث عند تحميل أوزان طرف ثالث | تنسيق `.pt/.pth` التقليدي يعتمد على وحدة `pickle` في بايثون | اعتماد **`safetensors.torch`** لتخزين الموترات الصافية والتحقق من بصمة `SHA-256` |
| **4. عشوائية غير قابلة لإعادة الإنتاج في `DataLoader`** | تغيّر ترتيب الدفعات والنتائج بين تشغيلين متتاليين | إهمال تمرير `torch.Generator` و`worker_init_fn` إلى `DataLoader` | تثبيت بذرة موحدة وتمرير `generator` مخصّص و`seed_worker` صراحةً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يوضح توزيع الذاكرة بين الأوزان والتدرجات وحالات `AdamW` ومقارنة زمن وتباين `train()` مقابل `eval() + inference_mode()`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/pytorch2_foundations.py --out /tmp/sdc_t03_s01b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_pytorch2_foundations_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [PyTorch Tutorials — Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) — التوثيق التطبيقي الرسمي لبناء `Dataset` وإعداد `DataLoader` بكفاءة.
- [PyTorch Tutorials — Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) — الدليل الرسمي لمصرّف `PyTorch 2.x` و`TorchDynamo` وتشخيص فواصل الرسم البياني.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — مرجع تنسيق `SafeTensors` الآمن والسريع الخالي من `pickle` لحفظ أوزان `PyTorch`.

### شروحات فيديو مختارة (YouTube)
- [PyTorch Foundation — torch.compile: The Missing Manual](https://www.youtube.com/watch?v=rew5CSUaIXg) *(EN — شرح هندسي مباشر من فريق PyTorch حول آلية `torch.compile` وفواصل الرسم البياني ومتى تستخدمه)*.
- [The Augmented — PyTorch Dataloading Explained (Made Simple)](https://www.youtube.com/watch?v=Jo8lCFLMpCQ) *(EN — شرح عملي لتدفق `Dataset` و`DataLoader` والدفعات في `PyTorch`)*.

---

[المحطة السابقة: الموترات والتفاضل التلقائي](../01-tensors-and-autodiff/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات الشبكات العصبية](../02-neural-network-fundamentals/README.md)
