# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أساسيات PyTorch 2.x وتدفقات GPU

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إتقان انضباط `nn.Parameter` و`register_buffer`، وضبط حتمية `DataLoader`، والتمييز الكمي بين `train()` و`eval()` و`torch.inference_mode()`، وتنفيذ دورة حفظ وتحميل خالية من `pickle` عبر `safetensors.torch` مع بصمة `SHA-256`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_pytorch2_foundations_checkpoint.py`](tests/test_pytorch2_foundations_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **انضباط `Parameter` و`Buffer`** | انتقال `weight` و`running_scale` مع `.to()` وبقاء `plain_attr` عالقاً | إثبات غياب الخاصية غير المسجّلة عن `state_dict()` والتحويلات التلقائية |
| **حتمية `DataLoader`** | `same_seed_exact_match == True` + تغيّر الترتيب ببذرة مختلفة | مطابقة بتّية تامة للدفعات عبر تشغيلين بنفس `Generator` و`seed_worker` |
| **فصل `train()` و`inference_mode()`** | `train_std > 0.05` + `eval_std == 0.0` + `is_inference() == True` | إثبات تجميد `BatchNorm` وإيقاف `Dropout` وتعطيل تتبع المناظير في `inference_mode` |
| **نقطة حفظ `SafeTensors` + `SHA-256`** | `bitwise_parity == True` + `len(sha256) == 64` | حفظ وإعادة تحميل جميع الموترات بدقة بتّية تامة دون `pickle` |
| **معاينة `AMP` والرسوم `--out`** | `amp_used_bfloat16 == True` + ملف `PNG` صالح (`\x89PNG`) | سلامة `torch.amp.autocast(bfloat16)` وحساب بصمة الذاكرة وتصدير الرسم |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة أخطاء `nn.Module` و`SafeTensors` (10 دقائق)
افحص [`examples/pytorch2_foundations.py`](examples/pytorch2_foundations.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يمتلك `output` الصادر من `torch.inference_mode()` الخاصية `is_inference() == True` بينما يعطي `torch.no_grad()` القيمة `False`؟
2. لماذا يُعدّ `safetensors.torch.load_file` محصّناً ضد ثغرات `RCE` التي تهدّد `torch.load(..., weights_only=False)`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `verify_safe_checkpoint_roundtrip(model, target_path)`:
1. استخرج قاموس الأوزان المتلاصقة على `CPU` (`v.detach().cpu().contiguous()`) واحفظه عبر `safetensors.torch.save_file`.
2. احسب بصمة `SHA-256` للملف المحفوظ وأعد تحميل الموترات عبر `safetensors.torch.load_file`.
3. تحقّق من التطابق البتّي لكل مفتاح عبر `torch.equal` وأرجع قاموساً يضم `sha256` و`num_tensors` و`bitwise_parity`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/pytorch2_foundations.py --out /tmp/sdc_t03_s01b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_pytorch2_foundations_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `nn.Parameter` و`register_buffer` والسمات غير المسجّلة داخل `nn.Module`.
- [ ] ضبط `DataLoader` حتمي واستخدام `model.eval()` مع `torch.inference_mode()` و`safetensors.torch`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_pytorch2_foundations_checkpoint.py`](tests/test_pytorch2_foundations_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 02 — أساسيات الشبكات العصبية**](../02-neural-network-fundamentals/README.md).

[العودة إلى صفحة المحطة](README.md)
