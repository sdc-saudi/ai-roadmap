[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [المحطة السابقة: مشروع بحثي قابل لإعادة الإنتاج](../20-reproducible-research-project/README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع المستوى المحترف — `Optimize and document scalable DL pipeline` | تحسين وتوثيق خط تعلّم عميق قابل للتوسع

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`03-deep-learning`) — مشروع التخرّج للمستوى المحترف (`Level 4 Capstone`) |
| **الوقت الواقعي** | **1500 دقيقة (`25 ساعة`)** (`300 د` بناء حزمة البيانات متعددة الشرائح وبصمة `SHA-256` التدفقية وشبكة `Pre-Norm RMSNorm + SwiGLU` بتدريب `BF16` وتجميع التدرجات + `420 د` تنفيذ `LoRA` والدمج صفري الكلفة وتدقيق `Per-Channel INT8` وحفظ `SafeTensors` وتصدير `ONNX Runtime` + `420 د` بناء بوابات الإطلاق الحية لفجوة الشرائح و`FGSM` و`ECE` و`Student-t` و`SDAIA / PDPL` + `360 د` اختبارات السيناريوهات الخمسة وواجهة `sdc-dl-release` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` وحزمة قابلة للتثبيت عبر `starter/pyproject.toml` (`sdc-dl-release`) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المحترف (`16` و`17` و`18` و`19` و`20`) |
| **الحزم الفعلية** | `torch>=2.5`، `safetensors>=0.4`، `onnxruntime>=1.19`، `onnxscript>=0.1`، `scipy>=1.13`، `pyyaml>=6.0`، `numpy>=1.26`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [Advanced Portfolio + Specialized DL Certification](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-professional/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/scalable_dl_pkg/__init__.py`](starter/scalable_dl_pkg/__init__.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق مشروع التخرّج

يمثّل هذا المشروع التتويج الشامل لمسار **التعلّم العميق (`Deep Learning`)** عبر بناء حزمة إنتاجية حقيقية قابلة للتثبيت (`scalable_dl_pkg`) توحّد التدريب الموفّر للذاكرة، والتكييف والضغط، والتصدير المحمول، والإحصاء البحثي الدقيق، وبوابة السلامة والإنصاف الحية:

1. **البيانات متعددة الشرائح والتدريب بالدقة المختلطة (`data_and_model.py`):**
   - توليد وتحميل مجموعة بيانات متعددة الشرائح (`cohort_riyadh` و`cohort_jeddah` و`cohort_dammam`) مع **تجزئة تدفقية كاملة (`Streaming SHA-256`)** تكتشف فوراً أي تعديل ولو في السطر الأخير من الملف (`Tail-Row Tampering`).
   - تدريب شبكة **`Pre-Norm nn.RMSNorm + SwiGLU`** باستخدام **`torch.amp.autocast(bfloat16)`** و**تجميع التدرجات الدقيق (`Gradient Accumulation K=2`)** مع إثبات تطابق التدرجات مع الدفعة الكاملة.
2. **التكييف والضغط والتصدير المحمول الآمن (`compress_and_export.py`):**
   - حقن محوّلات **`LoRA (r=4)`** ودمج الأوزان في طبقات `nn.Linear` بتطابق عددي `< 1e-5`.
   - تدقيق التكميم التناظري لكل قناة **`Per-Channel INT8`** (نسبة الضغط وجودة `SQNR dB` ودقة التحقق).
   - حفظ الأوزان بصيغة **`SafeTensors`** الخالية من `pickle` مع بيان `SHA-256`، ثم تصدير النموذج عبر **`torch.onnx.export(..., dynamo=True)` (`onnxscript`)** والتحقق من التطابق العددي في **`onnxruntime.InferenceSession` (`max_abs_diff < 1e-4`)**.
3. **بوابات الإطلاق الحية القابلة للوصول وواجهة الطرفية (`audit_and_cli.py` + `cli.py`):**
   - حساب **فجوة الشرائح الحقيقية (`Subgroup Disparity`)** مباشرةً من تنبؤات النموذج لكل شريحة (دون أي أرقام ثابتة مبرمجة مسبقاً!).
   - حساب متانة **`FGSM` ($L_\infty$)** ومعايرة **`ECE`** وفواصل ثقة **`Student-t`** (`scipy.stats.t.ppf`) متعددة البذور، وتدقيق بطاقة النموذج `YAML` وامتثال **`SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`**.
   - إصدار تقرير `ReleaseAuditReport` بصيغة `JSON` مع رمز خروج حتمي (`0` للاعتماد `PROMOTED` أو `1` للرفض `REJECTED` مع رموز البوابات الفاشلة).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الإنتاجي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **التدريب وتجميع التدرجات** | **`Pre-Norm RMSNorm + SwiGLU` + `BF16 Autocast` + `Gradient Accumulation`** | أضف `FSDP2` و`Activation Checkpointing` عند تجاوز حجم النموذج ذاكرة بطاقة واحدة | التدريب بدقة `FP32` كاملة دون مبرر أو نسيان قسمة الخسارة على $K$ أثناء التجميع |
| **التوزيع والاستدلال المحمول** | **دمج `LoRA` + حفظ `SafeTensors` + تصدير `ONNX Runtime` ببوابة تطابق `< 1e-4`** | استخدم `TensorRT-LLM` أو `vLLM` لخدمة النماذج اللغوية الضخمة على عناقيد `GPU` | شحن ملفات `.pt` غير مفحوصة أو النشر إلى `ONNX` دون اختبار تطابق عددي فعلي |
| **بوابة الاعتماد والإنصاف** | **بوابة حية تقيس `SHA-256` و`Subgroup Gap` و`FGSM` و`ECE` و`PDPL` من مخرجات النموذج الفعلية** | أضف هجوم `PGD` متعدد الخطوات واختبار تنافسي خارجي للأنظمة الطبية والمالية الحرجة | كتابة بوابات إنصاف صورية لا تصل أبداً لحالة الرفض (`Dead Unreachable Gates`) |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DATA["Multi-Cohort Dataset CSV<br/>Streaming SHA-256 Integrity"] --> TRAIN["Pre-Norm RMSNorm + SwiGLU<br/>BF16 Autocast + Grad Accum (K=2)"]
    TRAIN --> LORA["LoRA Adaptation + Zero-Cost Merge (< 1e-5)<br/>+ Per-Channel INT8 Audit"]
    LORA --> EXP["SafeTensors SHA-256 Manifest<br/>+ ONNX Runtime Parity (< 1e-4)"]
    EXP --> GATE["Live Release Gate (CLI)<br/>Subgroup Gap + FGSM + ECE + Student-t + PDPL"]
    GATE --> DEC{"Deterministic Exit Code<br/>0: PROMOTED | 1: REJECTED"}
```

تتحقق بوابة الاعتماد الإنتاجي آلياً من أربع علاقات رياضية أساسية على النموذج المدمج $f_{\theta'}$:

$$\nabla_\theta \mathcal{L}_{\text{full}} = \frac{1}{K}\sum_{k=1}^{K}\nabla_\theta \mathcal{L}_k, \qquad \Delta_{\text{ONNX}} = \left\|f_{\theta'}^{\text{PyTorch}}(x) - f_{\theta'}^{\text{ORT}}(x)\right\|_\infty < 10^{-4}$$

$$\text{Gap}_{\text{cohort}} = \max_{g}\operatorname{Acc}(g) - \min_{g}\operatorname{Acc}(g) \le 0.05, \qquad \text{CI}_{95\%}(\bar{a}) = \bar{a} \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt{n}}$$

---

## 3. متطلبات القبول والتشغيل (`Proof-of-Build` — 5 سيناريوهات حقيقية)

شغّل أداة الإطلاق الطرفية وحزمة اختبارات القبول من داخل مجلد المشروع (تثبت الاختبارات السيناريوهات الخمسة: الاعتماد النظيف، والتلاعب بآخر سطر في البيانات، وانحراف مخرجات `ONNX`، واختراق عدالة الشرائح الحقيقي، واختراق متانة `FGSM` أو معايرة `ECE`):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 PYTHONPATH=starter python3 -m scalable_dl_pkg.cli --work-dir /tmp/sdc_t03_p4_run --report-json /tmp/sdc_t03_p4_report.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 4. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | عتبة القبول الموضوعية |
| :--- | :---: | :--- |
| **سلامة البيانات والتدريب (`SHA-256` و`SwiGLU` و`BF16` و`Grad Accum`)** | 25% | كشف التلاعب بالسطر الأخير وتطابق تجميع التدرجات `< 1e-5` |
| **التكييف والضغط والتصدير (`LoRA` و`INT8` و`SafeTensors` و`ONNX`)** | 25% | دمج `LoRA < 1e-5` وضغط `INT8 > 3.0x` وتطابق `ONNX Runtime < 1e-4` |
| **بوابة السلامة والإنصاف الحية (`Subgroup` و`FGSM` و`ECE` و`PDPL`)** | 30% | إثبات قابلية وصول جميع بوابات الرفض الخمسة (`exit 1`) والاعتماد النظيف (`exit 0`) |
| **جودة الحزمة المعيارية واختبارات `pytest` وتقرير `Pydantic v2`** | 20% | حزمة `pyproject.toml` مع `sdc-dl-release` واجتياز `tests/test_capstone.py` بنسبة `100%` |

---

## 5. المصادر التقنية المفتوحة (متحقق منها حياً — HTTP 200)

- [PyTorch Documentation — Exporting Models to ONNX](https://docs.pytorch.org/docs/stable/onnx.html) — المرجع الرسمي للتصدير المحمول باستخدام `torch.onnx.export` و`onnxscript`.
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/) — تشغيل جلسات الاستدلال والتحقق من التطابق العددي عبر منصات العتاد المختلفة.
- [Hugging Face — SafeTensors Documentation](https://huggingface.co/docs/safetensors/index) — حفظ الأوزان بدون ثغرات `pickle` والتحقق من سلامة الملفات.
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار المعياري لحوكمة النماذج وإدارة المخاطر قبل الإطلاق الإنتاجي.

---

## 6. تتويج المسار والخطوة التالية

تهانينا بإتمام **مسار التعلّم العميق (`Deep Learning`)** بالكامل عبر مستوياته الأربعة! وثّق إنجازك في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) وانتقل إلى أحد المسارات التخصصية التالية:
- [**المسار 04 — اللغة والذكاء التوليدي (`NLP & Generative AI`)**](../../../04-nlp-generative-ai/README.md)
- [**المسار 06 — الرؤية الحاسوبية (`Computer Vision`)**](../../../06-computer-vision/README.md)

---

[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md)
