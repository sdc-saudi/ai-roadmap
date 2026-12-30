# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التنظيم والتطبيع (Regularization & Normalization)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الرياضي والبرمجي من مطابقة `ManualRMSNorm` مع `torch.nn.RMSNorm` (`< 1e-6`)، وقياس انتشار التدرج عبر `12` طبقة (`Plain` مقابل `Post-Norm` مقابل `Pre-Norm RMSNorm`)، وإثبات مآزق `BatchNorm1d` الثلاثة، وتشغيل تجربة `Dropout + AdamW` المفصول، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_reg_norm_checkpoint.py`](tests/test_reg_norm_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مطابقة `ManualRMSNorm` مع `torch.nn.RMSNorm`** | خطأ `forward` و`dx` و`dgamma` أقل من `1e-6` | دقة الاشتقاق البرمجي والتمرير الخلفي لطبقة `RMSNorm` |
| **انتشار التدرج عبر `12` طبقة** | `pre_norm > 100 * plain` ونسبة `max/min` في `Pre-Norm` أدق من `Post-Norm` | إثبات انهيار الشبكة المسطحة وتفوق المسار المتبقي `Pre-Norm + RMSNorm` |
| **مآزق `BatchNorm1d` مقابل `RMSNorm`/`LayerNorm`** | `ValueError` عند `bs=1` + انزياح `> 1.0` + تسرّب `<PAD> > 0.2` مقابل `< 1e-6` | إثبات استقلالية `RMSNorm` و`LayerNorm` عن حجم الدفعة وترتيبها وحشوها |
| **تجربة `Dropout` + `AdamW` المفصول** | انخفاض `final_val_loss` و`final_gen_gap` و`weight_l2_norm` مع دقة `>= 72%` | أثر التنظيم الصحيح وفصل `weight_decay` في كبح فرط التخصيص |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور لانتشار التدرج وحساسية التطبيع وتجربة التعميم |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — مراجعة تشخيص الأعماق ومآزق `BatchNorm1d` (8 دقائق)
افحص [`examples/reg_and_norm_lab.py`](examples/reg_and_norm_lab.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يرفع `nn.BatchNorm1d` استثناء `ValueError` عند تمرير عينة واحدة في وضع `.train()` بينما يمرّرها في وضع `.eval()`؟
2. لماذا نستثني معاملات `ndim < 2` (الانحيازات وأوزان `gamma` في التطبيع) من اضمحلال الوزن في `_build_adamw_param_groups`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `manual_group_norm(x, num_groups, eps)`:
1. أعد تشكيل الموتر `(B, C, H, W)` إلى `(B, num_groups, C // num_groups, H, W)`.
2. احسب المتوسط والتباين عبر الأبعاد `(2, 3, 4)` داخل كل مجموعة وعينة مستقلة تماماً عن حجم الدفعة `B`.
3. طبّع الموتر وأعد تشكيله إلى `(B, C, H, W)` ثم قارنه مع `torch.nn.functional.group_norm` بدقة `< 1e-5`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/reg_and_norm_lab.py --out /tmp/sdc_t03_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_reg_norm_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم يعقوبي المسار المتبقي `Pre-Norm` وسبب تفوق `RMSNorm` في الشبكات العميقة الحديثة.
- [ ] التمييز العملي بين الحالات التي ينجح فيها `BatchNorm` والحالات التي يفشل فيها صمتاً أو صراحةً.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_reg_norm_checkpoint.py`](tests/test_reg_norm_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 07 — معماريات الشبكات الالتفافية**](../07-cnn-architectures/README.md).

[العودة إلى صفحة المحطة](README.md)
