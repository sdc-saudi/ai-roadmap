[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: تشخيص الأخطاء وقابلية التفسير العميقة](../15-debugging-and-interpretability/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Fine-tune and benchmark advanced model` | ضبط دقيق ومقارنة معيارية لنموذج متقدم

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`03-deep-learning`) — مشروع المستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **1020 دقيقة (`17 ساعة`)** (`180 د` بناء الشبكة الأساسية `Pre-Norm RMSNorm + SwiGLU` ومجموعة بيانات الانزياح المجالي + `300 د` تنفيذ `Full-FT` و`LoRA (r=4)` و`DoRA (r=4)` والتحقق من دمج الأوزان `< 1e-5` ومحاسبة ذاكرة `AdamW / QLoRA` + `270 د` تقطير المعلم المدمج إلى طالب مدمج وحفظ `SafeTensors` للمحوّل والنموذج المدمج مع `SHA-256` + `270 د` اختبارات `pytest` وتقرير `Pydantic v2` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` وحزمة `PyTorch` معيارية عبر `starter/pyproject.toml` |
| **المتطلبات السابقة** | إكمال محطات المستوى المتقدم (`11` و`12` و`13` و`14` و`14b` و`15`) |
| **الحزم الفعلية** | `torch>=2.5`، `safetensors>=0.4`، `numpy>=1.26`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [NVIDIA-Certified Associate (NCA)](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/l3_peft_pkg/`](starter/l3_peft_pkg/__init__.py) · [`starter/l3_peft_pkg/run_l3_benchmark.py`](starter/l3_peft_pkg/run_l3_benchmark.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يركّب هذا المشروع الختامي مهارات المستوى المتقدم في حزمة `PyTorch` معيارية (`l3_peft_pkg`) تنفّذ دورة التكييف والضغط والنشر الآمن لنموذج عصبي حديث على مجال مستهدف منزاح (`Domain Shift`):

1. **الشبكة الأساسية الحديثة (`backbone.py`):** بناء شبكة أساسية متعددة الطبقات من نوع **`Pre-Norm nn.RMSNorm + SwiGLU`** (`gate_proj` و`up_proj` و`down_proj`) تُدرَّب مسبقاً على المجال المصدري، إلى جانب نموذج طالب مدمج (`CompactStudentClassifier`) أصغر بأكثر من `20x` للسيناريوهات الطرفية.
2. **المقارنة المعيارية بين `Full-FT` و`LoRA` و`DoRA` والتقطير (`peft_and_kd.py`):**
   - **خط الأساس (`Full Fine-Tuning`):** تحديث `100%` من الأوزان وحساب كلفة حالات `BF16 + AdamW` الفعلية.
   - **محوّلات `LoRA (r = 4)` و`DoRA (r = 4)`:** حقن المحوّلات في جميع الإسقاطات الخطية لشبكات `SwiGLU` والرأس، والتحقق من تطابق الخطوة صفر وبقاء الأوزان الأساسية مجمدة (`drift == 0.0`) ودمج الأوزان بدقة `< 1e-5`.
   - **تقطير المعرفة (`Teacher -> Student KD`):** تقطير النموذج المدمج المتكيّف (المعلم) إلى الطالب المدمج عبر خسارة اللوجيتات المليّنة بدرجة الحرارة $\tau^2 D_{\text{KL}}$ + محاذاة التمثيلات الوسيطة مع إثبات التفوّق الواضح على التدريب من الصفر.
3. **التخزين الآمن بصيغة `SafeTensors` وتقرير `Pydantic v2` (`run_l3_benchmark.py`):** حفظ محوّل `LoRA` فقط (`lora_adapter_only.safetensors`) والنموذج المدمج (`swiglu_lora_merged.safetensors`) مع بصمات `SHA-256` وإثبات التطابق الصفري بعد إعادة التحميل (`0.0`)، مع إسقاط دقيق لذاكرة `7B` عبر `Full-FT` و`LoRA` و`DoRA` و`QLoRA 4-bit NF4`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **استراتيجية التكييف على مجال مستهدف** | **`LoRA` أو `DoRA` على جميع إسقاطات `SwiGLU` والانتباه مع دمج صفري الكلفة قبل النشر** | اختر `Full-FT` فقط للنماذج الصغيرة أو عند حقن معرفة لغوية/مجالية ضخمة جديدة | ترك المحوّل غير مدمج في الإنتاج عند خدمة مهمة وحيدة أو نسيان التحقق من `merge_diff < 1e-5` |
| **ضغط النموذج للاستدلال السريع على الحافة** | **تقطير `Teacher -> Student` باللوجيتات المليّنة ومحاذاة الميزات الوسيطة** | اكتفِ بالتكميم `INT8 / FP8` إذا كانت سعة النموذج الأساسي مطلوبة بالكامل | تدريب طالب صغير من الصفر على بيانات محدودة وضوضائية دون إشراف المعلم |
| **حوكمة ملفات الأوزان** | **حفظ محوّلات `SafeTensors` منفصلة مع `SHA-256` وتقارير `Pydantic v2` مهيكلة** | احفظ النسخة المدمجة أيضاً عند التوزيع المباشر لخوادم الاستدلال (`vLLM / TensorRT`) | استخدام `torch.save` (`pickle`) في خطوط الإنتاج أو تجاهل فحص التطابق بعد التحميل |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    SRC["Source Pretraining<br/>Pre-Norm RMSNorm + SwiGLU"] --> SPLIT{"Adaptation Strategy"}
    SPLIT --> FULL["Full Fine-Tuning<br/>(100% Params · 16B/p)"]
    SPLIT --> LORA["LoRA r=4<br/>W' = W_0 + (alpha/r) B A"]
    SPLIT --> DORA["DoRA r=4<br/>W' = m * (W_0 + s B A) / ||·||_c"]
    LORA --> MERGE["Zero-Overhead Merge (< 1e-5)<br/>+ Adapter & Merged SafeTensors"]
    MERGE --> KD["Logit + Feature KD<br/>Teacher -> 20x Smaller Student"]
    FULL --> REP["Pydantic v2 Benchmark Report<br/>& 7B QLoRA VRAM Table"]
    DORA --> REP
    KD --> REP
```

تجمع الحزمة بين ثلاث معادلات محورية متكاملة:

$$W'_{\text{LoRA}} = W_0 + \frac{\alpha}{r}\,BA, \qquad W'_{\text{DoRA}} = m \odot \frac{W_0 + \frac{\alpha}{r}\,BA}{\left\|W_0 + \frac{\alpha}{r}\,BA\right\|_c}$$

$$\mathcal{L}_{\text{KD}} = (1-\alpha)\,\mathcal{L}_{\text{CE}}(z^{(S)}, y) + \alpha\tau^2\,D_{\text{KL}}\!\left(p_\tau^{(T)} \,\|\, p_\tau^{(S)}\right) + \gamma\,\left\|\tilde{h}^{(T)} - \widetilde{W_{\text{proj}} h^{(S)}}\right\|_2^2$$

$$\text{State Bytes}_{\text{PEFT (BF16)}} = 2\Psi_{\text{frozen}} + 16\Psi_{\text{trainable}}, \qquad \text{State Bytes}_{\text{QLoRA (NF4)}} \approx 0.55\Psi_{\text{frozen}} + 16\Psi_{\text{trainable}}$$

---

## 3. متطلبات القبول والتشغيل (`Proof-of-Build`)

شغّل أداة المقارنة المعيارية وحزمة اختبارات القبول من داخل مجلد المشروع:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 starter/l3_peft_pkg/run_l3_benchmark.py --report-json /tmp/l3_peft_report.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 4. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | عتبة القبول الموضوعية |
| :--- | :---: | :--- |
| **صحة `SwiGLU` و`LoRA` و`DoRA` والدمج الصفري** | 30% | تطابق الخطوة صفر وبقاء $W_0$ مجمدة (`drift == 0.0`) ودمج `< 1e-5` وقفزة دقة `>= +20 pp` |
| **تقطير المعرفة (`Teacher -> Student KD`)** | 25% | نسبة ضغط `>= 20x` وتفوّق الطالب المقطّر بأكثر من `+4 pp` على التدريب من الصفر |
| **حفظ `SafeTensors` ومحاسبة `AdamW / QLoRA`** | 25% | تقليص حجم ملف المحوّل `> 75%` مع `SHA-256` وتطابق تحميل `0.0` وتوفير `QLoRA 7B > 95%` |
| **البنية المعيارية واختبارات `pytest` وتقرير `Pydantic v2`** | 20% | اجتياز `tests/test_capstone.py` بنسبة `100%` وإصدار `L3PEFTBenchmarkReport` صالح |

---

## 5. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] اجتياز جميع اختبارات [`tests/test_capstone.py`](tests/test_capstone.py) وتوليد تقرير `L3PEFTBenchmarkReport` بصيغة JSON.
- [ ] توثيق جداول مقارنة `Full-FT` و`LoRA` و`DoRA` و`Student+KD` وبصمات `SHA-256` في مستودعك الشخصي.
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومراجعة متطلبات شهادة `NVIDIA-Certified Associate (NCA)` في [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md) قبل الانتقال إلى [المستوى التالي: المحترف](../../level-4-professional/README.md).

---

[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: تشخيص الأخطاء وقابلية التفسير العميقة](../15-debugging-and-interpretability/README.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)
