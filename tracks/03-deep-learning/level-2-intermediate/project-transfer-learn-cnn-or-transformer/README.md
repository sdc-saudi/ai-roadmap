[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المحطة السابقة: نقل التعلّم](../10-transfer-learning/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `Transfer-learn CNN or transformer` | تطبيق نقل التعلّم على CNN أو Transformer

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`03-deep-learning`) — مشروع المستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **840 دقيقة (`14 ساعة`)** (`120 د` بناء بيانات التسلسلات متغيرة الطول و`DataLoader` مع `collate_fn` ديناميكي + `210 د` تنفيذ الشبكات الأساسية الثلاث المتكافئة الميزانية `Conv1d Residual/ConvNeXt` و`Packed GRU` و`Pre-Norm RMSNorm+RoPE+SDPA` + `270 د` خط التدريب المسبق وحفظ `SafeTensors` والتكييف ثنائي المراحل `Frozen Probe (BN.eval)` و`Differential-LR Fine-Tuning` مع `BF16` وتصدير `ONNX Runtime` + `240 د` اختبارات `pytest` وتقرير `Pydantic v2` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` وحزمة `PyTorch` معيارية عبر `starter/pyproject.toml` |
| **المتطلبات السابقة** | إكمال محطات المستوى المتوسط (`06` و`07` و`08` و`09` و`10`) |
| **الحزم الفعلية** | `torch>=2.5`، `safetensors>=0.4`، `onnxruntime>=1.19`، `onnxscript>=0.2`، `numpy>=1.26`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [NVIDIA DLI Deep Learning Certificate](https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+C-FX-01+V1) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/dl_transfer_pkg/`](starter/dl_transfer_pkg/__init__.py) · [`starter/dl_transfer_pkg/run_benchmark.py`](starter/dl_transfer_pkg/run_benchmark.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يركّب هذا المشروع الختامي جميع مهارات المستوى المتوسط (`06` – `10`) داخل حزمة `PyTorch` معيارية إنتاجية (`dl_transfer_pkg`) تقارن بعدالة تامة بين ثلاث معماريات حديثة في سيناريو **نقل التعلّم على تسلسلات متعددة القنوات ومتغيرة الطول** مع تصدير إنتاجي خالٍ من `pickle`:

1. **مجموعة بيانات تسلسلية متغيرة الطول (`dataset.py`):** مولّد إشارات رباعية القنوات بأطوال ديناميكية (`20–32` خطوة) لمجال مصدري غني (`4` فئات) ومجال مستهدف شحيح (`3` فئات، `15` عينة تدريب فقط)، مغلّفة في `VariableLengthSignalDataset` و`DataLoader` مزوّد بدالة `pad_signal_collate_fn` تصدر `(padded_x, lengths, pad_mask, labels)` دون أي تسرب لمواقع الحشو `<PAD>`.
2. **ثلاث شبكات أساسية (`Backbones`) تحت ميزانية معاملات متكافئة (`backbones.py`):**
   - `Conv1dResidualBackbone`: كتلة التفاف متبقية + كتلة عمقية قابلة للفصل على نمط `ConvNeXt` + تجميع مقنّع (`~8.4k` معامل).
   - `GRUPackedBackbone`: طبقة `nn.GRU` تستخدم `pack_padded_sequence` و`pad_packed_sequence` لمنع تحديث الحالة على `<PAD>` (`~8.0k` معامل).
   - `RoPEAttentionBackbone`: كتلة انتباه ذاتي حديثة تجمع بين `Pre-Norm nn.RMSNorm` + `RoPE` + `F.scaled_dot_product_attention` + `SwiGLU` (`~8.4k` معامل).
3. **خط نقل التعلّم ثنائي المراحل والتصدير الآمن (`transfer_and_export.py`):** تدريب مسبق حقيقي لكل شبكة أساسية وحفظها عبر `safetensors.torch.save_file` مع بصمة `SHA-256`، ثم مقارنة `Scratch` (تدرجات `Autograd` حقيقية) مقابل **المرحلة 1: `Frozen Linear Probe`** (`requires_grad=False` + `BatchNorm.eval()` مع إثبات ثبات تام للأوزان `drift == 0.0`) مقابل **المرحلة 2: `Differential-LR Fine-Tuning`** (`AdamW` بمجموعتي معاملات `lr_backbone = 2e-4` و`lr_head = 2e-3` + إحماء `LinearLR` + قص التدرج وقياس معيار التدرج)، ثم التحقق عبر `torch.amp.autocast(bfloat16)` وتصدير النموذج الفائز عبر `torch.onnx.export(dynamo=True)` مع إثبات التطابق العددي في `onnxruntime.InferenceSession` (`max_abs_diff < 1e-4`) وإخراج تقرير `Pydantic v2` (`TransferBenchmarkReport`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مقارنة المعماريات في نقل التعلّم** | **تثبيت ميزانية المعاملات (`< 12%` تباين) وبيانات التحميل نفسها عبر `Conv1d` و`GRU` و`Transformer`** | أضف قياس زمن الاستدلال `p95` واستهلاك الذاكرة عند الاستهداف الطرفي | مقارنة شبكة `Transformer` عملاقة بشبكة `CNN` صغيرة أو استخدام تدرجات ملفّقة |
| **حماية المعرفة المسبقة عند التكييف** | **تجميد الشبكة الأساسية و`BatchNorm.eval()` أولاً ثم فك تجميد جزئي بمعدل `0.1x`** | اكتفِ بنمط `Frozen Linear Probe` عند شحّ شديد جداً (`< 30` عينة) وتشابه مجالي عالٍ | فك تجميد كل الطبقات من البداية بمعدل تعلّم واحد أو ترك `BatchNorm` في وضع `.train()` |
| **التصدير الإنتاجي والتحقق** | **`SafeTensors + SHA-256` للتخزين + `torch.onnx.export` مع فحص `ONNX Runtime < 1e-4`** | استخدم `bf16` على `Ampere+` أو `fp16 + GradScaler` على `T4` لتسريع التدريب | نشر ملفات `pickle` غير موثوقة أو تخطي اختبار التطابق العددي بعد التصدير |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DS["1. dataset.py<br/>Variable-Length 4-Ch Signals<br/>Dynamic pad_signal_collate_fn"] --> BB["2. backbones.py (~8.0k-8.4k params)<br/>Conv1d Residual | Packed GRU | RoPE+SDPA"]
    BB --> PRE["3. Source Pretraining<br/>SafeTensors + SHA-256"]
    PRE --> AD["4. Target Adaptation (N=15)<br/>Scratch vs Frozen Probe (BN.eval)<br/>vs Diff-LR Fine-Tune (2e-4 / 2e-3)"]
    AD --> EXP["5. BF16 Autocast + ONNX Runtime<br/>Parity < 1e-4 & Pydantic Report"]
```

### المعادلات الحاكمة للتكافؤ المعماري والضبط التفاضلي والتحقق العددي

1. **ضبط تكافؤ ميزانية المعاملات بين المعماريات الثلاث:**
   نتحقق برمجياً من أن تشتت عدد معاملات الشبكات الأساسية $N_m$ يبقى محدوداً لعدالة المقارنة:

$$\Delta_{\text{budget}} = \frac{\max_m N_m - \min_m N_m}{\min_m N_m} < 0.12$$

2. **بوابة التطابق العددي بعد التصدير إلى `ONNX Runtime`:**
   يُرفض أي نموذج مُصدَّر إذا تجاوز الفارق المطلق الأعظم بين مخرجات `PyTorch` ومحرك `ONNX Runtime` عتبة القبول:

$$\max_{i, c} \left| \hat{z}^{\text{PyTorch}}_{i, c} - \hat{z}^{\text{ONNX}}_{i, c} \right| < 10^{-4}$$

---

## 3. أعطال مشاريع نقل التعلّم الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب الحشو `<PAD>` داخل التجميع أو `GRU`** | تراجع الدقة وتغير التنبؤات مع طول أطول عينة في الدفعة | حساب متوسط على كامل الطول أو إهمال `pack_padded_sequence` | استخدام `pad_mask` الصريح في التجميع و`pack_padded_sequence` في `GRU` |
| **2. تزييف التحديثات أو تجاهل التحقق من انجراف الأوزان** | ادعاء تجميد أو ضبط دقيق دون تغيّر فعلي متّسق في المعاملات | غياب اختبارات آلية تفحص `backbone_weight_drift` و`head_weight_drift` | إثبات `drift == 0.0` في المرحلة 1 و`drift > 1e-4` في المرحلة 2 و`Scratch` |
| **3. تدمير إحصائيات `BatchNorm` أثناء الضبط** | تفوّق غير متوقع للتدريب من الصفر رغم صحة الأوزان المسبقة | استدعاء `model.train()` دون إعادة تثبيت `BatchNorm1d` في `.eval()` | فرض `model.set_backbone_bn_eval()` في كل حقبة تكييف |
| **4. كسر تصدير `ONNX` مع `pack_padded_sequence`** | فشل `torch.onnx.export` على المسارات الديناميكية | تصدير نموذج يتوقع مدخلات متغيرة الطول دون غلاف ثابت الشكل | استخدام غلاف التصدير الثابت وتدقيق التطابق العددي عبر `onnxruntime.InferenceSession` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `PyTorch` متعددة الملفات جاهزة للتشغيل والتطوير:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة حزمة `dl_transfer_pkg`.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها (`torch` و`safetensors` و`onnxruntime` و`onnxscript` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- [`starter/dl_transfer_pkg/dataset.py`](starter/dl_transfer_pkg/dataset.py) — مجموعة البيانات متغيرة الطول ودالة `pad_signal_collate_fn` و`DataLoader`.
- [`starter/dl_transfer_pkg/backbones.py`](starter/dl_transfer_pkg/backbones.py) — الشبكات الأساسية الثلاث (`Conv1dResidualBackbone` و`GRUPackedBackbone` و`RoPEAttentionBackbone`) بميزانية معاملات متكافئة.
- [`starter/dl_transfer_pkg/transfer_and_export.py`](starter/dl_transfer_pkg/transfer_and_export.py) — التدريب المسبق وحفظ `SafeTensors` والتكييف ثنائي المراحل وفحص `BF16` وتصدير `ONNX Runtime` وتقرير `Pydantic v2`.
- [`starter/dl_transfer_pkg/run_benchmark.py`](starter/dl_transfer_pkg/run_benchmark.py) — نقطة التشغيل الموحّدة من الطرفية.

```bash
# التشغيل الكامل للمقارنة المعيارية من داخل مجلد المشروع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 starter/dl_transfer_pkg/run_benchmark.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **نزاهة `DataLoader` وتكافؤ ميزانية المعاملات** | 25% | صحة `pad_signal_collate_fn` وتكافؤ الشبكات الأساسية الثلاث ضمن `12%` |
| **حقيقية التدريب وفصل مرحلتي نقل التعلّم** | 30% | تدرجات `Autograd` حقيقية في `Scratch`، وثبات `drift == 0.0` في `Frozen Probe` مع `BN.eval()`، وتحديث مزدوج في `Diff-LR` |
| **الدقة المختلطة `BF16` وحفظ `SafeTensors` وتصدير `ONNX`** | 25% | بصمة `SHA-256` صالحة وفحص `autocast(bfloat16)` وتطابق `ONNX Runtime` بدقة `< 1e-4` |
| **جودة التوثيق وتقرير `Pydantic v2` وسرعة `pytest`** | 20% | اجتياز [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` دون تحذيرات مع تقرير `JSON` مكتمل |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [NVIDIA DLI Deep Learning Certificate](https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+C-FX-01+V1) — الشهادة التطبيقية الرسمية من معهد `NVIDIA Deep Learning Institute` في أساسيات التعلّم العميق بعد إتمام المستوى المتوسط.
- [PyTorch Tutorials — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — المرجع العملي الرسمي لبروتوكول نقل التعلّم والضبط الدقيق في `PyTorch`.
- [PyTorch Documentation — ONNX Export (`torch.onnx`)](https://docs.pytorch.org/docs/stable/onnx.html) — الدليل الرسمي لتصدير النماذج باستخدام `dynamo=True` و`onnxscript`.
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/) — التوثيق الرسمي لتشغيل النماذج المصدّرة والتحقق من الاستدلال العابر للمنصات.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ أوزان النماذج بأمان خالٍ من `pickle`.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` دون تحذيرات.
- [ ] نشر حزمة `dl_transfer_pkg` على GitHub مرفقة بجدول المقارنة وتقرير `TransferBenchmarkReport` وبصمات `SHA-256` ونتيجة تطابق `ONNX Runtime`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
