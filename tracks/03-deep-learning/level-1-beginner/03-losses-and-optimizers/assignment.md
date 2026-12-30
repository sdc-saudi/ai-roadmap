# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | دوال الخسارة والمحسّنات

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات الاستقرار العددي لحيلة `LogSumExp` وقواعد `IEEE-754` أمام قيم `logits` المتطرفة، والبرهنة العددية على تمايز اضمحلال الوزن المفصول في `AdamW` عن `Adam+L2`، وتدريب شبكة `PyTorch` بجدولة `Warmup+Cosine` وقص التدرج العالمي، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_losses_optimizers_checkpoint.py`](tests/test_losses_optimizers_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **معيار `IEEE-754` واستقرار `LogSumExp`** | `log(0) == -inf` و`0*(-inf) == NaN` وخطأ `< 1e-5` أمام `float64` | فشل الحساب الساذج عند `+/- 100` وبقاء `F.cross_entropy` و`F.binary_cross_entropy_with_logits` دقيقة ومنتهية |
| **تمايز `AdamW` عن `Adam + L2`** | تطابق معادلة الخطوة الأولى `< 1e-12` وتباعد فعلي `> 0.05` | إثبات انكماش أكبر وأكثر اتساقاً في `AdamW` عند التدرجات الكبيرة مقارنة بمحسّن `Adam + L2` |
| **جدولة `Warmup + Cosine` وقص التدرج** | صعود خطي خلال الإحماء ثم هبوط جيبي، ومعيار بعد القص `<= max_norm + 1e-5` | صحة تركيب `SequentialLR([LinearLR, CosineAnnealingLR])` والتزام `clip_grad_norm_` بالحد |
| **تقارب شبكة `CompactBenchmarkMLP`** | دقة تحقق `>= 85%` لكل من `AdamW` و`Adam` وهبوط الخسارة بوضوح | نجاح التدريب على البيانات الحلزونية غير متناظرة المقياس وتتبع تدرجات الطبقات |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) + `0` ملفات متروكة | تصدير اللوحة ثلاثية المحاور (`LR` + الخسارة + معايير التدرج) دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة الاستقرار العددي ومعادلة `AdamW` (10 دقائق)
افحص [`examples/losses_and_optimizers.py`](examples/losses_and_optimizers.py) وتحقق من النقاط التالية:
1. لماذا ينتج `NaN` في `naive_bce` عند `logit = 100.0, target = 1.0` رغم أن `log(0) = -inf`؟
2. لماذا ينكمش الوزن ذو التدرج الكبير (`g = 1.0`) بدرجة أكبر في `AdamW` منه في `Adam + L2` بنفس قيمة `weight_decay`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_warmup_cosine_adamw(model, base_lr, weight_decay, warmup_steps, total_steps)`:
1. افصل معاملات النموذج إلى مجموعتين في `AdamW`: أوزان ثنائية الأبعاد (`ndim >= 2`) تخضع لمعامل `weight_decay`، والانحيازات ومعاملات التطبيع (`ndim < 2`) بقيمة `weight_decay = 0.0`.
2. ركّب جدولة `SequentialLR` تجمع `LinearLR(start_factor=0.1)` لمدة `warmup_steps` يتبعها `CosineAnnealingLR(T_max=total_steps - warmup_steps)`.
3. أرجع الزوج `(optimizer, scheduler)` وتحقق من مسار معدل التعلّم وتوزيع `weight_decay` عبر المجموعتين.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/losses_and_optimizers.py --out /tmp/sdc_t03_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_losses_optimizers_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] اشتقاق حيلة `LogSumExp` وتفسير الفرق بين `log(0) = -inf` وبين `0 * (-inf) = NaN` وفق `IEEE-754`.
- [ ] التمييز الرياضي والعملي بين `AdamW` المفصول وبين `Adam + L2` واختيار الجدولة والقص المناسبين.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_losses_optimizers_checkpoint.py`](tests/test_losses_optimizers_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 04 — بناء الانتشار العكسي برمجياً**](../04-backpropagation-implementation/README.md).

[العودة إلى صفحة المحطة](README.md)
