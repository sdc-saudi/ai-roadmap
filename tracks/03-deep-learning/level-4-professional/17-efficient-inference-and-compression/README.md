[المحطة السابقة: اختيار المعمارية والقياس المعياري](../16-architecture-selection-and-benchmarking/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التدريب على نطاق واسع](../18-training-at-scale/README.md)

---

# المحطة 17 — `Efficient Inference & Compression` | الاستدلال الفعّال وضغط النماذج (`PTQ/QAT` و`Pruning` و`ONNX Runtime`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/17-efficient-inference-and-compression/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق التكميم المتماثل والتآلفي وقنوات القيم الشاذة ومقدّر `STE` + `45 د` مقارنة `Per-Tensor` مقابل `Per-Channel/NF4/FP8` واستعادة `INT4 QAT` + `45 د` التقليم غير المهيكل مقابل المهيكل وتصدير `ONNX Runtime` وإتمام `# TODO` + `40 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 16 — اختيار المعمارية والقياس المعياري](../16-architecture-selection-and-benchmarking/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/quantization_and_pruning.py`](examples/quantization_and_pruning.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_compression_inference_checkpoint.py`](tests/test_compression_inference_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تشغيل النماذج العميقة بدقة `FP32` الكاملة في الإنتاج يضاعف فاتورة الذاكرة (`VRAM`) وعرض نطاق `HBM` دون عائد دقة موازٍ؛ غير أن الضغط الساذج للأوزان قد يدمّر جودة التنبؤ فوراً إذا تجاهلنا **قنوات القيم الشاذة (`Outlier Channels`)** أو افترضنا خطأً أن تصفير الأوزان بقناع غير مهيكل يسرّع التنفيذ على العتاد الكثيف.

ينفّذ هذا المختبر في `PyTorch 2.x` و`ONNX Runtime` خط ضغط واستدلال حقيقياً ومتكاملاً:
- **التكميم المتماثل والتآلفي وعزل القيم الشاذة (`PTQ`) مقابل التدريب الواعي بالتكميم (`QAT` عبر `STE`):** تدريب شبكة `MLP` حقيقية ثم حقن قناة شاذة (`28x`) لإثبات تفوّق **التكميم لكل قناة (`Per-Channel INT8`)** و**الكتلي (`Blockwise NF4`)** و**`FP8 E4M3`** بأكثر من `50x` خفضاً في خطأ `MSE` على القنوات الطبيعية مقارنة بأسلوب `Per-Tensor INT8`؛ تليها تجربة **`QAT` بمقدّر المرور المباشر (`Straight-Through Estimator — STE`)** التي تستعيد دقة `INT4` بعد تدهورها الحاد تحت `PTQ` الساذج.
- **التقليم غير المهيكل (`Unstructured Mask`) مقابل التقليم المهيكل الفعلي (`Structured Channel Pruning`):** تطبيق `torch.nn.utils.prune.l1_unstructured` لإثبات أن شكل الموتر وعدد المعاملات الفيزيائي وعمليات `FLOPs` الكثيفة لا تتقلص رغم بلوغ التناثر `50%` (إلا بعتاد يدعم تناثر `2:4` شبه المهيكل)، مقابل **إعادة بناء طبقات `nn.Linear` أصغر فيزيائياً** تُخفض المعاملات والعمليات الكثيفة فعلياً بأكثر من `60%` مع الحفاظ على الدقة.
- **التصدير المحمول عبر `torch.onnx.export` (`onnxscript`) والتحقق في `ONNX Runtime` + تحجيم `KV-Cache`:** تصدير النموذج المقلم إلى ملف `.onnx` والتحقق من تطابق المخرجات مع `PyTorch` بدقة `max_abs_diff < 1e-4`، مع حساب بصمة `KV-Cache` بالغيغابايت الثنائي (`GiB`) بين `MHA` و`GQA` (`4x` توفير) و`GQA + FP8 KV` (`8x` توفير).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **نشر نموذج لغوي كبير على بطاقات `Hopper / Blackwell`** | **تكميم `FP8 (W8A8)` أو `AWQ / SmoothQuant (W4A16)` عبر `torchao` مع محرك `vLLM` (انظر [المسار 08 — المحطة 15a](../../../08-mlops-deployment/level-3-advanced/15a-llm-inference-engines-and-serving/README.md))** | استخدم `QAT (STE)` إذا كنت تستهدف دقة `INT4` على نموذج صغير أو مجال حساس يفقد الدقة مع `PTQ` | تطبيق `Per-Tensor INT8/INT4` على مصفوفات تحوي قنوات شاذة دون معايرة أو تحجيم كتلي |
| **نشر نماذج مدمجة متعددة المنصات (`CPU / Edge / Web`)** | **تقليم مهيكل للقنوات + تصدير عبر `torch.onnx.export(..., dynamo=True)` وتشغيله على `ONNX Runtime` مع تتبع كلفة التشغيل ([المسار 08 — المحطة 18](../../../08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/README.md))** | استخدم التكميم الديناميكي `INT8` لمعالجات `CPU` إذا كانت المصفوفات الخطية هي عنق الزجاجة الأساسي | الاعتماد على `l1_unstructured` وحدها وتوقع تسريع زمني فوري على نوى ضرب كثيفة قياسية |
| **توسيع طول السياق وعدد الطلبات المتزامنة** | **معمارية `GQA` مع تكميم `KV-Cache` إلى `FP8` وإدارة صفحات الذاكرة (`PagedAttention`)** | أبقِ `KV-Cache` بدقة `BF16` فقط في المهام الحساسة جداً للانجراف العددي عبر سياقات طويلة للغاية | استخدام `MHA` كاملة بدقة `FP16` عند دفعات كبيرة مما يستهلك كامل `VRAM` قبل امتلاء الحوسبة |

> **متى يدمر التكميم دقة النموذج؟**
> 1. **وجود قنوات قيم شاذة (`Emergent Outlier Channels`) مع مقياس واحد للموتر (`Per-Tensor`):** قناة واحدة أكبر بمقدار `25x` تجبر معامل التحجيم $s$ على التضخم، فتُسحَق أوزان بقية القنوات في مستويات تكميم قليلة جداً ويضيع الإرسال الرقمي (`SQNR` ينهار!).
> 2. **النماذج الصغيرة المفرطة التدريب (`Small Over-Trained Models`) تحت `INT4` الساذج:** كلما ارتفعت كثافة المعلومات لكل معامل في نموذج مدمج (`1B`–`8B` مدرَّب على تريليونات الرموز)، زادت حساسيته لخطأ التكميم الحاد دون `AWQ/Group-Wise` أو `QAT`.
> 3. **تكميم الطبقات الحساسة رقمياً (مثل `RMSNorm` وبوابات التوجيه في `MoE` وطبقة الإخراج `LM Head`):** هذه الطبقات صغيرة الحجم نسبياً لكن خطأً بسيطاً فيها يتضخم عبر كامل التوزيع الاحتمالي، لذا تُبقى دائماً بدقة `BF16/FP16`.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    BASE["1. Trained FP32 MLP"] --> QNT["2. Outlier-Aware PTQ & QAT (STE)<br/>Per-Channel / NF4 / FP8 vs Per-Tensor"]
    BASE --> PRN["3. Unstructured Mask vs<br/>Physical Structured Pruning"]
    PRN --> ONNX["4. torch.onnx.export (onnxscript)<br/>+ ONNX Runtime Parity (< 1e-4)"]
    ONNX --> KV["5. Binary GiB KV-Cache Sizing<br/>MHA -> GQA (4x) -> FP8 KV (8x)"]
```

### 1. التكميم المتماثل والتآلفي ونسبة الإشارة إلى ضوضاء التكميم (`SQNR`)

في التكميم المتماثل بعدد بتات $b$ (بمدى $[-q_{\max}, q_{\max}]$ حيث $q_{\max} = 2^{b-1}-1$) والتكميم التآلفي غير المتماثل (بمعامل تحجيم $s$ ونقطة صفر $z$):

$$s_{\text{sym}} = \frac{\max |W|}{q_{\max}}, \qquad q = \text{clip}\!\left(\text{round}\!\left(\frac{W}{s_{\text{sym}}}\right),\,-q_{\max},\,q_{\max}\right), \qquad \widehat{W} = q \cdot s_{\text{sym}}$$

$$s_{\text{aff}} = \frac{w_{\max} - w_{\min}}{2^b - 1}, \qquad z = \text{round}\!\left(-\frac{w_{\min}}{s_{\text{aff}}}\right), \qquad \text{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\|W\|_2^2}{\|W - \widehat{W}\|_2^2}\right)$$

### 2. قاعدة تدرج مقدّر المرور المباشر (`Straight-Through Estimator — STE`)

بما أن دالة التقريب $\text{round}(\cdot)$ مشتقتها صفر في كل مكان تقريباً، يُنفّذ `QAT` التكميم الحقيقي في التمرير الأمامي ويُمرّر التدرج مباشرةً في التمرير الخلفي عبر خدعة التفاضل:

$$\widetilde{W} = W + \text{stop\_grad}\!\left(\widehat{W} - W\right) \implies \frac{\partial \mathcal{L}}{\partial W} \approx \frac{\partial \mathcal{L}}{\partial \widetilde{W}}$$

### 3. تقليص عمليات `FLOPs` في التقليم المهيكل وحجم `KV-Cache`

عند تقليم الطبقتين المخفيتين بنسبة $r$ فيزيائياً من عرض $H$ إلى $H' = (1 - r) H$، تتقلص عمليات الضرب الكثيفة للطبقة الوسطى تربيعياً بعامل $(1 - r)^2$ (فالتقليم بنسبة `50%` يخفض عمليات الطبقة الوسطى إلى الربع `25%`!). أما ذاكرة `KV-Cache` بالغيغابايت الثنائي (`GiB` = $2^{30}$ بايت):

$$\text{KV}_{\text{GiB}} = \frac{2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b_{\text{elem}}}{2^{30}}$$

---

## 3. أعطال الضغط والاستدلال ودليل الإصلاح السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار الدقة عند تكميم `INT8/INT4` بعد التدريب** | هبوط حاد في `SQNR` ودقة التحقق رغم جودة `FP32` | قناة ذات قيم شاذة تضخّم معامل `scale` المشترك في `Per-Tensor` | الانتقال إلى `Per-Channel` أو `Blockwise (NF4/AWQ)` أو تفعيل `QAT` بمقدّر `STE` |
| **2. غياب تسريع الزمن بعد تقليم `50%` من الأوزان** | بقاء زمن الاستدلال وعدد المعاملات الفيزيائي دون تغيير | استخدام `l1_unstructured` الذي يضع أصفاراً في موتر كثيف بلا تغيير للأبعاد | تطبيق تقليم مهيكل يعيد بناء طبقات `nn.Linear` أصغر، أو استخدام عتاد يدعم تناثر `2:4` |
| **3. فشل تطابق `ONNX Runtime` مع `PyTorch`** | انحراف مخرجات يتجاوز `1e-4` أو فشل التتبع | بقاء النموذج في وضع `.train()` (`Dropout`/`BatchNorm`) أو عمليات غير مدعومة | تفعيل `model.eval()` والتصدير عبر `torch.onnx.export(..., dynamo=True)` ثم اختبار التطابق الرقمي |
| **4. نفاد الذاكرة أثناء التوليد طويل السياق** | انهيار `OOM` مع زيادة `batch_size` أو `seq_len` | تضخّم `KV-Cache` الخطي مع $B \cdot S \cdot H_{\text{kv}}$ | تفعيل `GQA` وتكميم `KV-Cache` إلى `FP8` وتقييد `max_num_seqs` في محرك التقديم |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مقارنة `SQNR` لعزل القيم الشاذة بين `Per-Tensor` و`Per-Channel/NF4/FP8`، واستعادة دقة `INT4` عبر `QAT (STE)`، والفارق الحقيقي في المعاملات و`FLOPs` بين التقليم غير المهيكل والمهيكل مع شارة تطابق `ONNX Runtime`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/quantization_and_pruning.py --out /tmp/sdc_t03_s17.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_compression_inference_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch torchao — Quantization & Compression Documentation](https://docs.pytorch.org/ao/stable/index.html) — المكتبة الرسمية الحديثة في `PyTorch` للتكميم (`FP8`/`INT8`/`INT4`) وضغط النماذج الإنتاجية.
- [PyTorch Tutorials — Pruning Tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) — الدليل الرسمي لواجهة `torch.nn.utils.prune` ومقارنة التناثر غير المهيكل والمهيكل.
- [PyTorch Tutorials — Export a Model to ONNX (`onnxscript`)](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) — الدليل الرسمي لتصدير نماذج `PyTorch 2.x` إلى صيغة `ONNX` والتحقق من تطابقها.
- [ONNX Runtime — Official Inference Engine Documentation](https://onnxruntime.ai/docs/) — مرجع محرك الاستدلال المحمول عالي الأداء عبر المعالجات والبطاقات.
- [Xiao et al. — SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs](https://arxiv.org/abs/2211.10438) — تحليل قنوات القيم الشاذة ونقل صعوبة التكميم من التفعيلات إلى الأوزان.
- [Lin et al. — AWQ: Activation-Aware Weight Quantization for LLM Compression](https://arxiv.org/abs/2306.00978) — حماية القنوات البارزة لتحقيق تكميم `W4A16` عالي الدقة.
- [Ainslie et al. — GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) — تقليص حجم `KV-Cache` بمقدار `4x`–`8x` عبر مشاركة رؤوس المفاتيح والقيم.

### شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN — كيف يقلص التكميم حجم النموذج ويضاعف سرعة الاستدلال)*.
- [AI Star Pick — ONNX Runtime: High-Performance Cross-Platform ML Inference Engine](https://www.youtube.com/watch?v=dxYDzroFv6Y) *(EN — دورة التصدير إلى `ONNX` وتسريع الاستدلال عبر `ONNX Runtime`)*.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — كفاءة الاستدلال والذاكرة والضغط في الأنظمة الإنتاجية)*.

---

[المحطة السابقة: اختيار المعمارية والقياس المعياري](../16-architecture-selection-and-benchmarking/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التدريب على نطاق واسع](../18-training-at-scale/README.md)
