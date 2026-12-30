[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة السابقة: حلقات التدريب في PyTorch](../05-training-loops/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)

---

# مشروع المستوى المبتدئ — `Train and compare basic neural nets` | تدريب ومقارنة شبكات عصبية أساسية

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`03-deep-learning`) — مشروع المستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **600 دقيقة (`10 ساعات`)** (`90 د` بناء بيانات الحلقات غير الخطية الخالية من تسرب $r^2$ و`Dataset/DataLoader` + `150 د` بناء المعماريات الثلاث `LinearBaseline` و`ReLUMLP` و`ResidualSiLUMLP` بميزانية معاملات متكافئة + `180 د` محرك التدريب `AdamW + Warmup/Cosine + clip_grad_norm_` وبوابة حفظ دفعة واحدة والحفظ عبر `SafeTensors + SHA-256` وتقرير `Pydantic v2` + `180 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `PyTorch` معيارية عبر `starter/pyproject.toml` مع حفظ `SafeTensors` واختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المبتدئ (`01` و`01b` و`02` و`03` و`04` و`05`) |
| **الحزم الفعلية** | `torch>=2.5`، `safetensors>=0.4`، `numpy>=1.26`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/neural_bench_pkg/`](starter/neural_bench_pkg/__init__.py) · [`starter/neural_bench_pkg/run_benchmark.py`](starter/neural_bench_pkg/run_benchmark.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يركّب هذا المشروع الختامي مهارات المستوى المبتدئ الست في حزمة `PyTorch` معيارية إنتاجية (`neural_bench_pkg`) لمقارنة المعماريات العصبية بعدالة تامة، مع القضاء الكامل على **غشّ تسرب الميزة الشعاعية $r^2 = x_0^2 + x_1^2$** الذي كان يجعل المسألة قابلة للفصل الخطي ويبطل الغرض من الشبكات غير الخطية:

1. **مجموعة بيانات حلقية غير خطية نظيفة (`dataset.py`):** ثلاث حلقات متحدة المركز بمدخلات إحداثية خام `(x0, x1)` بالإضافة إلى مقياسين جدوليّين نظيفين دون أي عمود $r^2$ أو مسافة قطرية، مع تدقيق آلي (`verify_no_radial_leakage`) وتقسيم طبقي صارم (`60% Train / 20% Val / 20% Locked Test`) ومعايرة محسوبة من شريحة التدريب وحدها ومغلّفة في `Dataset` و`DataLoader` ببذرة ثابتة.
2. **ثلاث معماريات `nn.Module` بميزانية معاملات مضبوطة (`models.py`):**
   - `LinearBaseline`: خط الأساس الخطي الذي يثبت استحالة فصل الحلقات خطياً.
   - `ReLUMLP`: شبكة `MLP` كلاسيكية بطبقتين مخفيتين (`hidden_dim=48`، نحو `2,739` معاملاً) مع تهيئة `Kaiming` و`Dropout`.
   - `ResidualSiLUMLP`: معمارية حديثة تعتمد **`Pre-Norm LayerNorm` + وصلة متبقية (`Skip Connection`) + `SiLU` + `Dropout`** (`hidden_dim=34`، نحو `2,791` معاملاً) بميزانية معاملات متكافئة ضمن `2%` من `ReLUMLP`.
3. **محرك تدريب موثوق وحفظ `SafeTensors` مع بصمة `SHA-256` (`trainer.py`):** محسّن `AdamW` + جدولة `SequentialLR([LinearLR, CosineAnnealingLR])` + `clip_grad_norm_` + بوابة إلزامية لاختبار حفظ دفعة واحدة (`overfit_one_batch_check` بعتبة `< 0.05`) + توقف مبكر يحفظ أفضل وزن عبر `safetensors.torch.save_file` ويستعيده عبر `load_file` ويتحقق من تطابق `logits` (`torch.allclose`) وبصمة `SHA-256` قبل لمس شريحة الاختبار المقفلة، ثم يُخرج تقرير `Pydantic v2` (`NeuralBenchmarkReport`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مقارنة المعماريات بعدالة** | **تثبيت التقسيم والجدولة وميزانية المعاملات ومقارنة الشبكات ضد `LinearBaseline`** | وسّع المقارنة إلى `FLOPs` وزمن الاستدلال `p95` عند النشر الفوري | مقارنة شبكة بسعة `50k` معامل ضد أخرى بسعة `2k` معامل والادعاء بتفوّق المعمارية |
| **معمارية `MLP` العميقة الحديثة** | **`Pre-Norm LayerNorm` + وصلة متبقية + `SiLU/GELU` + `Dropout`** | استخدم `ReLUMLP` مسطحاً في النماذج فائقة الصغر المقيّدة بالزمن | إضافة عمق دون تطبيع أو وصلات متبقية أو تسريب ميزات هندسية مثل $r^2$ |
| **اختيار الفائز وحفظ الأوزان** | **اختيار الفائز عبر `Val Loss` وحفظه بصيغة `SafeTensors` + بصمة `SHA-256` ثم تقييم `Locked Test` مرة واحدة** | أضف `K-Fold CV` إذا كان حجم البيانات صغيراً جداً (`< 500` عينة) | اختيار أفضل معمارية بناءً على شريحة الاختبار أو حفظ أوزان بصيغة `pickle` غير مدققة |
| **بوابة السلامة قبل التدريب** | **تشغيل `overfit_one_batch_check` (`loss < 0.05`) قبل تشغيل المقارنة الكاملة** | يمكن تعطيلها فقط في تشغيلات الاستدلال المجمدة | إهدار وقت المقارنة على خط تدريب مكسور لم يُختبر على دفعة واحدة |

> **متى لا تستخدم `MLP` أساسياً في الإنتاج؟**
> على البيانات الجدولية المهيكلة الصغيرة والمتوسطة (`< 100k` صف) تظل أشجار التعزيز التدرجي (`LightGBM / CatBoost`) خط الأساس الأقوى والأسرع. أما عندما تحمل البيانات بنية مكانية (`الصور`) أو تسلسلية (`النصوص والصوت`) فانتقل في المستويات التالية من هذا المسار إلى الشبكات الالتفافية (`CNNs`) وآليات الانتباه (`Transformers`) مع الإبقاء على نفس انضباط هذا المشروع: اختبار الدفعة الواحدة، ميزانية المعاملات المتكافئة، حفظ `SafeTensors + SHA-256`، وعزل الاختبار المقفل.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DS["1. dataset.py<br/>3-Class Rings (Zero r^2 Leak)<br/>Train 60% / Val 20% / Locked Test 20%"] --> OV["2. Overfit-1-Batch Gate<br/>loss < 0.05"]
    OV --> M1["LinearBaseline"]
    OV --> M2["ReLUMLP (~2.74k params)"]
    OV --> M3["ResidualSiLUMLP (~2.79k params)"]
    M1 --> TR["3. trainer.py<br/>AdamW + Warmup/Cosine + Clip<br/>Early Stopping -> SafeTensors + SHA-256"]
    M2 --> TR
    M3 --> TR
    TR --> EVAL["4. Locked Test & Pydantic Report<br/>Exact Logit Reload Parity (allclose)"]
```

### المعادلات الحاكمة لكتلة `Pre-Norm Residual` وتدقيق غياب تسرب $r^2$

1. **كتلة البقية ذات التطبيع المسبق (`Pre-Norm Residual Block`):**
   تسمح الوصلة المتبقية بتمرير التدرج مباشرةً عبر المسار الهوياتي $I$ فتمنع تلاشي التدرجات:

$$h_{\text{out}} = h + W_2\,\text{SiLU}\!\left(W_1\,\text{LayerNorm}(h) + b_1\right) + b_2$$

2. **تدقيق انعدام تسرب الميزة الشعاعية ($r^2$):**
   نتحقق برمجياً من أن الارتباط الخطي لكل عمود مدخل $x_{:,j}$ مع $r^2 = x_0^2 + x_1^2$ يبقى ضئيلاً جداً:

$$\max_{j \in \{0, \dots, d-1\}} \left|\rho\!\left(x_{:,j},\; x_0^2 + x_1^2\right)\right| < 0.25$$

---

## 3. أعطال المقارنة المعيارية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسريب ميزة هندسية تحل المسألة خطياً ($r^2$)** | يحقق النموذج الخطي دقة `> 90%` على حلقات دائرية! | حقن `x0^2 + x1^2` ضمن المدخلات كما في النسخ القديمة | إزالة أي ميزة شعاعية وتشغيل `verify_no_radial_leakage` آلياً في الاختبارات |
| **2. تباين سعات غير عادل بين المعماريات** | تتفوق معمارية واحدة فقط لأن عدد معاملاتها `10x` أكبر | اختيار `hidden_dim` عشوائياً دون حساب عدد المعاملات | ضبط `ReLUMLP` (`2,739`) و`ResidualSiLUMLP` (`2,791`) ضمن فارق `< 10%` |
| **3. تقييم `Locked Test` قبل استعادة أفضل وزن** | تذبذب نتائج الاختبار أو تراجعها عن أفضل حقبة تحقق | إهمال تحميل ملف `SafeTensors` الأفضل بعد التوقف المبكر | استعادة `load_file(ckpt_path)` والتحقق عبر `torch.allclose` قبل لمس `test_loader` |
| **4. تلف صامت أو استبدال ملف وزن غير مرصود** | تغيّر مخرجات الاستدلال بعد النقل دون تنبيه | غياب بصمة تحقق تشفيرية لملفات الأوزان | حساب وتخزين بصمة `SHA-256` لكل ملف `.safetensors` داخل `CheckpointManifestEntry` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `PyTorch` متعددة الملفات جاهزة للتشغيل والتوسيع:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة حزمة `neural_bench_pkg`.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها (`torch` و`safetensors` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- [`starter/neural_bench_pkg/dataset.py`](starter/neural_bench_pkg/dataset.py) — مولّد الحلقات غير الخطية الخالي من تسرب $r^2$ ومدقّق التسرب و`Dataset/DataLoader`.
- [`starter/neural_bench_pkg/models.py`](starter/neural_bench_pkg/models.py) — المعماريات الثلاث (`LinearBaseline` و`ReLUMLP` و`ResidualSiLUMLP`) بميزانية معاملات متكافئة.
- [`starter/neural_bench_pkg/trainer.py`](starter/neural_bench_pkg/trainer.py) — محرك التدريب `AdamW + Warmup/Cosine + clip_grad_norm_` وبوابة الدفعة الواحدة وحفظ `SafeTensors + SHA-256` وتقرير `Pydantic v2`.
- [`starter/neural_bench_pkg/run_benchmark.py`](starter/neural_bench_pkg/run_benchmark.py) — نقطة التشغيل الموحّدة من الطرفية.

```bash
# التشغيل الكامل للمقارنة المعيارية من داخل مجلد المشروع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 starter/neural_bench_pkg/run_benchmark.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **نظافة البيانات وانعدام تسرب $r^2$** | 25% | اجتياز `verify_no_radial_leakage` وعزل معايرة الميزات على `Train` فقط |
| **تكافؤ ميزانية المعاملات وبوابة الدفعة الواحدة** | 25% | تطابق ميزانية `ReLUMLP` و`ResidualSiLUMLP` ضمن `15%` وهبوط اختبار الدفعة الواحدة `< 0.05` |
| **التفوّق الملموس على `LinearBaseline` في `Locked Test`** | 25% | تفوق كل من `ReLUMLP` و`ResidualSiLUMLP` على `LinearBaseline` بهامش دقة `>= 25%` |
| **حفظ `SafeTensors` وبصمة `SHA-256` وتطابق `logits`** | 25% | تطابق `torch.allclose` بعد إعادة التحميل وصحة تقرير `Pydantic v2` ونجاح `pytest` بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) — الشارة الرقمية الرسمية الموثّقة من `IBM SkillsBuild` في أساسيات الذكاء الاصطناعي بعد إتمام المستوى المبتدئ.
- [PyTorch Tutorials — Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) — المرجع الرسمي لحلقات التدريب والتحقق القياسية في `PyTorch`.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ وتحميل أوزان النماذج بأمان وسرعة.
- [PyTorch Documentation — torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) — الصياغة الرسمية لمحسّن `AdamW` واضمحلال الوزن المفصول.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات في أقل من `3` ثوانٍ.
- [ ] نشر حزمة `neural_bench_pkg` على GitHub مع جدول المقارنة وتقرير `NeuralBenchmarkReport` وبصمات `SHA-256`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)
