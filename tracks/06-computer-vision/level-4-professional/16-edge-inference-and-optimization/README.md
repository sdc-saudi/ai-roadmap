[المحطة السابقة: مراقبة الانجراف والهجمات الخصامية وتدقيق التحيز](../../level-3-advanced/15-robustness-and-dataset-bias/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md)

---

# المحطة 16 — `Edge inference and optimization` | الاستدلال على الأجهزة الطرفية وتكميم `ONNX INT8` وإزالة انحراف التجهيز

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/16-edge-inference-and-optimization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع تصدير `ONNX` وتكميم `ONNX Runtime` وتشغيل غير متصل بالكامل) |
| **الوقت الواقعي** | **180 دقيقة** (`30 د` معادلات الالتفاف العمقي القابل للفصل والتكميم المتماثل ودمج التجهيز في الرسم البياني + `85 د` مختبر تصدير `torch.onnx.export` وتكميم `onnxruntime.quantization.quantize_dynamic` ومقارنة الحجم والكمون والدقة وإثبات انهيار انحراف التجهيز وحله عبر الرسم المدمج + `45 د` تحدي المتعلّم `# TODO` لبناء التكميم المتماثل لكل قناة `Per-Channel INT8` + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتقدم — حزمة تقييم الرؤية-اللغة والوضعية والمتانة](../../level-3-advanced/project-vision-language-or-pose-analysis/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/edge_conv_int8_optimizer.py`](examples/edge_conv_int8_optimizer.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_edge_onnx_checkpoint.py`](tests/test_edge_onnx_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل نقل نماذج الرؤية الحاسوبية من بيئة التدريب (`PyTorch`) إلى كاميرات الحافة (`Jetson` والهواتف وخوادم `CPU`) لسببين هندسيين متلازمين:
1. **تكلفة الحوسبة وحجم الأوزان (`FP32` مقابل `ONNX INT8`):** استخدام الالتفاف القياسي مع أوزان `FP32` يستنزف الذاكرة وعرض النطاق؛ لذلك نجمع بين **المعمارية الخفيفة (`Depthwise-Separable Conv` مع `GroupNorm`)** التي تخفض عمليات `MACs` بنحو `8.41×`، ثم نصدّر النموذج فعلياً عبر **`torch.onnx.export`** ونكمّم أوزانه إلى **`INT8`** باستخدام **`onnxruntime.quantization.quantize_dynamic`** لنحقق تقليصاً حقيقياً في حجم الملف يتجاوز **`3.3×`** مع تشابه جيب تمام (`Cosine Similarity >= 0.999`) ودون فقدان دقة التصنيف.
2. **انحراف التجهيز الصامت بين التدريب والخدمة (`Training-Serving Preprocessing Skew`):** حتى لو نجح التكميم بدقة `100%`، فإن خطأً شائعاً في بيئة الإنتاج مثل قراءة صورة عبر `cv2.imread()` بترتيب قنوات `BGR` بدلاً من `RGB`، أو نسيان قسمة البكسلات `uint8` على `255.0`، أو استبدال تغيير الحجم المضاد للتعرّج (`Pillow LANCZOS`) بطريقة `cv2.INTER_NEAREST` يؤدي إلى **انهيار صامت للدقة من `100%` إلى `27.8%`**! والحل الإنتاجي الجذري هو **دمج تحويل `uint8 -> float32` وتطبيع `ImageNet` مباشرة داخل رسم `ONNX` المصدّر (`Baked Preprocessing Graph`)** ليقبل النموذج صوراً خاماً `uint8 RGB` بتطابق عددي **`max_abs_diff < 1e-4`**.

### مصفوفة القرار الهندسي (أواخر 2026): مسارات النشر الطرفي والتكميم

| سيناريو النشر الطرفي | المحرك والتكميم الموصى به (2026) | نقطة القوة الحاسمة | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **خوادم `CPU` وحواف متعددة المنصات** | **`ONNX Runtime` (`quantize_dynamic` / `Static PTQ`)** | استقلالية كاملة عن `PyTorch` في الإنتاج وتقليص فوري لحجم الأوزان `~3×` | تشغيل بيئة تدريب `PyTorch` كاملة داخل حاوية طرفية محدودة الذاكرة |
| **وحدات `NVIDIA Jetson / T4 / L4`** | **`ONNX -> TensorRT FP16/INT8`** | دمج الطبقات (`Layer Fusion`) ومضاعفة الإنتاجية عبر `Tensor Cores` | تكميم `INT8` الساكن دون مجموعة معايرة تمثّل مشاهد الليل والإضاءة |
| **منع انحراف التجهيز بين `Python` و`C++`** | **دمج التطبيع والتحجيم داخل رسم `ONNX` (`Baked Graph`)** | عقد إدخال واحد (`uint8 RGB`) يزيل أخطاء `BGR` والتحجيم نهائياً | تكرار معادلات `mean/std` وترتيب القنوات يدوياً في كود العميل |
| **دقة حرجة مع تكميم عميق (`INT8/INT4`)** | **`PyTorch torchao` + التدريب الواعي بالتكميم (`QAT`)** | استعادة الدقة المفقودة عند وجود قيم شاذة (`Outliers`) في التفعيلات | تطبيق تكميم `Per-Tensor` واحد على طبقات متفاوتة المدى الديناميكي |

> **لماذا نستخدم `GroupNorm` بدلاً من `BatchNorm2d` في مختبرات الحافة التمهيدية والاختبارات الموزعة؟**
> طبقات `GroupNorm` تحسب المتوسط والتباين داخل مجموعات القنوات لكل صورة على حدة، ما يجعل سلوك النموذج مستقراً وحتمياً عبر معالجات `CPU` المختلفة حتى مع دفعات صغيرة (`Batch Size = 1`) في البث الفوري، دون الاعتماد على إحصائيات تشغيلية متقلبة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["صورة خام uint8 RGB"] --> EXP["تصدير torch.onnx.export"]
    EXP --> FP32["نموذج ONNX FP32"]
    FP32 --> QNT["تكميم quantize_dynamic إلى INT8"]
    QNT --> ORT["جلسة ONNX Runtime والتحقق من Cosine وAcc"]
    RAW --> BAKED["رسم ONNX مدمج التجهيز Baked Graph"]
    BAKED --> PAR["تطابق عددي تحت 1e-4 بلا انحراف"]
```

### 1. نسبة خفض العمليات في الالتفاف العمقي القابل للفصل

لتطبيق مرشح التفاف بحجم $K \times K$ على خريطة خصائص بمدخل $C_{\text{in}}$ ومخرج $C_{\text{out}}$ وأبعاد مكانية $H \times W$، فإن نسبة عمليات `MACs` مقارنة بالالتفاف القياسي هي:

$$\frac{\text{MACs}_{\text{DW-Sep}}}{\text{MACs}_{\text{Std}}} = \frac{H \cdot W \cdot \left(K^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}\right)}{H \cdot W \cdot K^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{K^2}$$

عند $K = 3$ و$C_{\text{out}} = 128$ تنخفض التكلفة الحسابية إلى نحو $\frac{1}{8.41}$ من الالتفاف القياسي!

### 2. التكميم المتماثل `INT8` وتضمين التجهيز داخل الرسم

يُحوَّل الوزن أو التفعيل الحقيقي $x \in \mathbb{R}$ إلى صحيح بإشارة $q \in [-127, 127]$ عبر معامل التحجيم $s$، بينما يطبّق الرسم المدمج التطبيع مباشرة داخل عقد `ONNX`:

$$s = \frac{\max_i |x_i|}{127}, \qquad q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right), -127, 127\right), \qquad \hat{x}_{\text{norm}} = \frac{\frac{x_{\text{uint8}}}{255} - \mu}{\sigma}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار الدقة بعد النشر رغم `100%` في التقييم** | هبوط مفاجئ في دقة التصنيف عند ربط كاميرا `OpenCV` | تمرير مصفوفة `BGR` مباشرة إلى نموذج مدرّب على `RGB` | فرض تحويل `cv2.COLOR_BGR2RGB` ودمج عقد التجهيز داخل `ONNX` |
| **2. انجراف التوقعات على الحواف الدقيقة والنصوص** | ارتفاع خطأ `Logits` بين بايبلاين التدريب وخدمة `C++` | اختلاف خوارزمية تغيير الحجم (`cv2.INTER_NEAREST` مقابل `Pillow LANCZOS`) | توحيد مرشح تحجيم مضاد للتعرّج واختبار `pixel MAE` في بوابة `CI` |
| **3. زيادة حجم ملف `INT8` أو بطؤه عن المتوقع** | تكميم لا يقلص الحجم أو يضيف عقد `Dequantize` كثيرة | تكميم شبكة صغيرة جداً أو طبقات غير مدعومة بالتسريع الصحيح على العتاد | قياس الحجم الفعلي وزمن الاستدلال عبر `onnxruntime.InferenceSession` على العتاد المستهدف |
| **4. كسر التكافؤ الرقمي بعد تصدير `ONNX`** | تجاوز `max_abs_diff` حد `1e-3` بين `PyTorch` و`ONNX` | بقاء النموذج في وضع `model.train()` أو اختلاف `opset_version` | استدعاء `model.eval()` دائماً وفحص `onnx.checker.check_model` ومقارنة المخرجات آلياً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مقارنة حجم الملف والكمون والدقة بين `ONNX FP32` و`ONNX INT8`، وانهيار الدقة تحت انحراف التجهيز (`BGR Swap` و`Unscaled uint8` و`cv2 Nearest`) مقابل التطابق الكامل للرسم المدمج (`Baked ONNX`)، وتوزيع فروق التكميم (`Logit Residuals`)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/edge_conv_int8_optimizer.py --out /tmp/sdc_t06_s16.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_edge_onnx_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Howard et al. — MobileNets: Efficient CNNs for Mobile Vision](https://arxiv.org/abs/1704.04861) — الورقة المؤسسة للالتفاف العمقي القابل للفصل وتقليص عمليات `MACs` على الأجهزة الطرفية.
- [ONNX Runtime — Quantize ONNX Models (Dynamic & Static INT8)](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) — الدليل الرسمي لتكميم نماذج `ONNX` وتقليص الحجم والكمون في بيئة الإنتاج.
- [PyTorch Official Docs — Exporting Models to ONNX (`torch.onnx`)](https://docs.pytorch.org/docs/stable/onnx.html) — المرجع الرسمي لتصدير شبكات `PyTorch` والتحقق من سلامة الرسم المصدّر.
- [PyTorch `torchao` — Quantization & Edge Optimization](https://docs.pytorch.org/ao/stable/index.html) — المكتبة الرسمية الحديثة من `PyTorch` لتكميم وضغط النماذج (`INT8` و`INT4` و`FP8`).
- [Jacob et al. — Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) — الأساس الرياضي للتكميم والتدريب الواعي بالتكميم (`QAT`) والتنفيذ الصحيح بالكامل.

### شروحات فيديو مختارة (YouTube)
- [PyTorch Foundation — Deep Dive on PyTorch Quantization (Chris Gottbrath)](https://www.youtube.com/watch?v=c3MT2qV5f9w) *(EN — شرح معمّق من فريق `PyTorch` لآليات التكميم وتقليص حجم النماذج وتسريع الاستدلال)*.
- [Neuralearn — Practical Post Training Quantization of an Onnx Model](https://www.youtube.com/watch?v=Y90nwPSPItE) *(EN — تطبيق عملي كامل لتكميم نماذج الرؤية عبر `ONNX Runtime` والتحقق من الدقة)*.

---

[المحطة السابقة: مراقبة الانجراف والهجمات الخصامية وتدقيق التحيز](../../level-3-advanced/15-robustness-and-dataset-bias/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md)
