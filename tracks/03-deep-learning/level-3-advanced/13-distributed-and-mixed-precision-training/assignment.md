# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التدريب الموزع والدقة المختلطة (`AMP/BF16` و`DDP` و`FSDP2`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الرقمي المباشر من حدود `IEEE-754` لموترات `float16` و`bfloat16` عبر `torch.finfo`، وتشغيل `torch.amp.autocast(BF16)` وآلة `GradScaler` لإنقاذ التدرجات الصغيرة وكشف الطفح، وإثبات التطابق التام لتراكم التدرجات (`< 1e-5`) على `LayerNorm` مقابل خطأ نسيان `/ K` وفشل `BatchNorm`، وحساب ذاكرة `DDP / ZeRO / FSDP2`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_distributed_amp_checkpoint.py`](tests/test_distributed_amp_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **دقة حدود `IEEE-754` الحقيقية** | `FP16 min_normal = 2^-14` و`min_subnormal = 2^-24` و`BF16 < 1.2e-38` | التحقق عبر `torch.finfo` وموترات حقيقية من عدم تصفير `2^-24` وتصفير ما دون `2^-25` |
| **تشغيل `BF16 AMP` وآلة `GradScaler`** | مخرج `bfloat16` وأوزان `float32` + إنقاذ `rel_err < 1e-3` وتراجع `0.5x` | سلامة `autocast` وإنقاذ تدرج `FP16` مصفّر وكشف `inf` وتخطي الخطوة |
| **تكافؤ تراكم التدرجات ومصيدة `BatchNorm`** | `exact_diff < 1e-5` و`unscaled_ratio == 4.0` و`bn_diff > 1e-3` | إثبات التكافؤ الجبري مع `loss / K` وفضح تضخم `K` وفشل `BatchNorm` |
| **معادلات `DDP/ZeRO/FSDP2` و`All-Reduce`** | تطابق دقيق لحسابات `7B @ 8 GPUs` و`allreduce_diff < 1e-6` | دقة صيغ $16\Psi$ و$(4+12/N)\Psi$ و$(2+14/N)\Psi$ و$16\Psi/N$ وعامل $2\frac{N-1}{N}$ |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (نطاق `FP16/BF16` + تراكم التدرجات + ذاكرة `7B`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `IEEE-754` و`GradAccum` و`FSDP2` (10 دقائق)
افحص [`examples/mixed_precision_ddp_sim.py`](examples/mixed_precision_ddp_sim.py) وأجب عملياً عما يلي:
1. ما الفرق العددي الدقيق في `torch.float16` بين القيم الواقعة في $[2^{-24}, 2^{-14})$ وبين القيم الأصغر من $2^{-25}$؟ ولماذا لا تحتاج `bfloat16` إلى `GradScaler`؟
2. لماذا يتجاوز نموذج `7B` سعة بطاقة `80 GB` تحت `DDP` (`104.3 GiB`) بينما يتسع بسهولة تحت `FSDP2` على `8` بطاقات (`13.0 GiB`)؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `fsdp2_vs_ddp_memory_and_comm_gb(params_billions, n_gpus)`:
1. احسب ذاكرة الحالات لكل بطاقة بالجيجابايت (`GiB = 1024**3`) في `DDP` ($16\Psi$) وفي `FSDP2 / ZeRO-3` ($16\Psi / N$).
2. احسب حجم اتصال `Ring All-Reduce` لتدرجات `BF16` لكل بطاقة في `DDP`: $2\frac{N-1}{N} \cdot 2\Psi$ وفي `FSDP2`: $3\frac{N-1}{N} \cdot 2\Psi$.
3. تحقق من أن نسبة الذاكرة `ddp_gb / fsdp2_gb == n_gpus` ونسبة الاتصال `fsdp2_comm_gb / ddp_comm_gb == 1.5`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/mixed_precision_ddp_sim.py --out /tmp/sdc_t03_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_distributed_amp_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز الدقيق بين أصغر عدد عادي ($2^{-14}$) وأصغر عدد دون عادي ($2^{-24}$) في `FP16` مقابل نطاق `BF16`.
- [ ] إثبات تكافؤ تراكم التدرجات على `LayerNorm` وتفسير سبب كسر `BatchNorm` لهذا التكافؤ.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_distributed_amp_checkpoint.py`](tests/test_distributed_amp_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 14 — استراتيجيات الضبط الدقيق**](../14-fine-tuning-strategies/README.md).

[العودة إلى صفحة المحطة](README.md)
