# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | حلقات التدريب في PyTorch

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء حلقة تدريب وتقييم `PyTorch` قياسية على بيانات حلزونية غير خطية من 3 فئات (`Dataset` + `DataLoader` + `nn.Module`)، واجتياز اختبار حفظ دفعة واحدة (`< 0.05`)، وتفعيل توقف مبكر يحفظ ويستعيد أفضل نقطة فحص عبر `SafeTensors`، ومقارنة أثر `Dropout + AdamW Weight Decay`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_training_loops_checkpoint.py`](tests/test_training_loops_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **اختبار حفظ دفعة واحدة (`Overfit 1 Batch`)** | `final_loss < 0.05` ودقة `>= 99%` | إثبات سلامة التمرير الأمامي والخلفي والمحسّن قبل التدريب الكامل |
| **حفظ واستعادة `SafeTensors` الفعليان** | ملف `.safetensors` صالح + تطابق `restored_val_loss` مع `best_val_loss` (`< 1e-6`) | عدم ضياع أفضل نموذج بعد التوقف المبكر والتحقق من الاستعادة الحقيقية من القرص |
| **عقد `model.train()` مقابل `model.eval()`** | حتمية التقييم (`eval_deterministic=True`) وعشوائية `Dropout` في التدريب | الالتزام الصارم بوضع التقييم `eval()` مع `torch.inference_mode()` |
| **أداء النموذج المنظّم على الحلزون غير الخطي** | دقة تحقق مستعادة `>= 85%` وخسارة `< 0.45` | قدرة الشبكة العصبية الفعلية على تعلم حدود غير خطية متعددة الفئات |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) + `0` ملفات متروكة | تصدير اللوحة ثلاثية المحاور (دفعة واحدة + منحنى التوقف المبكر + فجوة التعميم) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة عقد الخطوات الخمس والاستعادة عبر `SafeTensors` (10 دقائق)
افحص [`examples/pytorch_style_training_loop.py`](examples/pytorch_style_training_loop.py) وتأكد من فهمك العملي لما يلي:
1. لماذا نُجري معايرة الميزات (`mean` و`std`) على `X_tr` وحدها ثم نطبّقها على `X_va`؟
2. كيف يضمن `save_file(state_cpu, path)` و`load_file(path)` استعادة دقيقة لقيمة `best_val_loss` حتى لو ارتفعت الخسارة في الحقب الأخيرة قبل التوقف المبكر؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `run_gradient_accumulation_step(model, optimizer, micro_batches, max_grad_norm)`:
1. صفّر التدرجات مرة واحدة قبل الحلقة عبر `optimizer.zero_grad(set_to_none=True)`.
2. لكل دفعة مصغرة `(xb, yb)` احسب خسارة `F.cross_entropy(model(xb), yb) / len(micro_batches)` ونفّذ `loss.backward()` لتراكم التدرج المتوسط الصحيح.
3. بعد الحلقة طبّق `clip_grad_norm_(model.parameters(), max_grad_norm)` ثم `optimizer.step()` وأرجع متوسط الخسارة ومعيار التدرج قبل القص.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/pytorch_style_training_loop.py --out /tmp/sdc_t03_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_training_loops_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] إتقان عقد الخطوات الخمس والتبديل الصارم بين `model.train()` و`model.eval()` + `torch.inference_mode()`.
- [ ] تطبيق اختبار حفظ دفعة واحدة والحفظ/الاستعادة الفعلية عبر `SafeTensors`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_training_loops_checkpoint.py`](tests/test_training_loops_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المبتدئ**](../project-train-compare-basic-neural-nets/README.md).

[العودة إلى صفحة المحطة](README.md)
