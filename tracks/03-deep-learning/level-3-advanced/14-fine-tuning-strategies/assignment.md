# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | استراتيجيات الضبط الدقيق الفعّال (`LoRA` و`DoRA` و`QLoRA`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء طبقتي `LoRALinear` و`DoRALinear` في `PyTorch` مع إثبات التطابق الصفري عند الخطوة `0` وتجميد $W_0$ تماماً والدمج الصفري الكلفة بدقة `< 1e-5`، وحساب ميزانية ذاكرة `QLoRA NF4 + AdamW` لنموذج `7B`، وحفظ محوّل `SafeTensors` فقط وإعادة تحميله بتطابق تام، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_peft_lora_dora_checkpoint.py`](tests/test_peft_lora_dora_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **هوية الخطوة صفر ودمج `LoRA`** | `step0_diff == 0.0` و`base_drift == 0.0` و`merge_diff < 1e-5` | سلامة تهيئة $B=\mathbf{0}$ وبقاء $W_0$ مجمدة وتكافؤ الدمج $W_0 + \frac{\alpha}{r}BA$ |
| **فصل المقدار والاتجاه ودمج `DoRA`** | `step0_diff < 1e-5` و`base_drift == 0.0` و`merge_diff < 1e-5` | دقة تطبيق $m \odot \frac{W_0 + sBA}{\|W_0 + sBA\|_c}$ وتطابق الطبقة المدمجة |
| **محاسبة ذاكرة `QLoRA 7B`** | `Full ~104.3 GiB` و`LoRA ~13.7 GiB` و`QLoRA < 5.0 GiB` (`> 95%` توفير) | دقة حساب أوزان `NF4` (`0.55 B/param`) وحالات `AdamW` (`12 B/trainable`) |
| **حفظ محوّل `SafeTensors` فقط** | تقليص حجم الملف `> 65%` و`reload_diff == 0.0` وبصمة `SHA-256` | استخلاص موترات المحوّل القابلة للتدريب فقط وإعادة تركيبها بلا خطأ |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (منحنيات الخسارة + الدقة + ذاكرة `7B`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص `LoRALinear` و`DoRALinear` ومحاسبة الذاكرة (10 دقائق)
افحص [`examples/lora_adapter_finetune.py`](examples/lora_adapter_finetune.py) وأجب عملياً عما يلي:
1. لماذا يُثبَّت `self.magnitude` في `DoRALinear` عند $\|W_0\|_c$ في التهيئة الأولية؟ وماذا يحدث للخطوة صفر إذا هُيّئ بالقيمة `1.0` بدلاً من ذلك؟
2. كيف يتغير توفير الذاكرة في `QLoRA` لنموذج `7B` عندما ترتفع الرتبة من `r = 16` (`0.6%`) إلى `r = 128` (`4.8%`)؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `estimate_peft_state_vram_gib(params_billions, trainable_ratio, quant_bits)`:
1. احسب أوزان النموذج الأساسي بالبايت لكل معامل (`2.0` عند `16` بت، أو `0.55` عند `4` بت مع التكميم المزدوج).
2. احسب ذاكرة المحوّل والتدرجات وحالات `AdamW` للمعاملات القابلة للتدريب (`16.0 * trainable_ratio * psi`).
3. أعد قاموساً يحوي `base_gib` و`trainable_state_gib` و`total_gib` و`savings_pct` مقارنة بالضبط الكامل (`16 * psi`).

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/lora_adapter_finetune.py --out /tmp/sdc_t03_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_peft_lora_dora_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] إثبات تطابق الخطوة صفر (`0.0`) والدمج الصفري الكلفة (`< 1e-5`) لكل من `LoRALinear` و`DoRALinear`.
- [ ] التحقق من تفوّق `QLoRA 4-bit NF4` في خفض ذاكرة حالات نموذج `7B` بأكثر من `95%`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_peft_lora_dora_checkpoint.py`](tests/test_peft_lora_dora_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 14b — محاذاة ما بعد التدريب والتقطير**](../14b-post-training-alignment-and-distillation/README.md).

[العودة إلى صفحة المحطة](README.md)
