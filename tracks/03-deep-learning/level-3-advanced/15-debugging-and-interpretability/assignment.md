# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تشخيص الأخطاء وقابلية التفسير العميقة (`Hooks` و`IG` و`SAE`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنفيذ بوابة `Overfit-One-Batch` وخطافات `PyTorch` الأمامية والخلفية لالتقاط موت `ReLU` وانفجار التدرج و`NaN`، وحساب `Integrated Gradients` مع إثبات مسلّمة الاكتمال (`< 1e-2`)، وتدريب مشفر ذاتي متناثر `SAE` يحقق $R^2 \ge 0.85$ بتناثر منخفض ($L_0 \le 5$)، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_dl_debugging_interp_checkpoint.py`](tests/test_dl_debugging_interp_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **بوابة `Overfit-One-Batch`** | هبوط خسارة `>= 95%` على السليم وفشل المعطّل | قدرة البوابة على كشف خلل التوصيل أو التحديث قبل التدريب الكامل |
| **خطافات `Forward / Backward`** | `HEALTHY` للسليم + كشف `Dead-ReLU` و`Exploding` و`NaN` | التقاط أمراض التدريب آلياً عبر `register_forward_hook` و`register_full_backward_hook` |
| **مسلّمة الاكتمال في `Integrated Gradients`** | `completeness_err < 1e-2` وعزل الميزتين `{0, 1}` | دقة التكامل العددي وتفوّق الميزات الحقيقية بأكثر من `3x` على الضوضاء |
| **التفسير الآلي عبر `SAE`** | `R^2 >= 0.85` و`mean_L0 <= 5.0` ومحاذاة `cosine >= 0.85` | فك تراكب الميزات بتناثر فعلي وإعادة بناء دقيقة مع تطبيع أعمدة مفكك التشفير |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (الخطافات + `IG` + `SAE`) |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة الخطافات ومسلّمة `IG` و`SAE` (8 دقائق)
افحص [`examples/dl_diagnostics_and_saliency.py`](examples/dl_diagnostics_and_saliency.py) وأجب عملياً عما يلي:
1. لماذا يجب تطبيع أعمدة مفكك التشفير $W_{\text{dec}}$ إلى معيار وحدوي بعد كل خطوة تحسين في `SparseAutoencoder`؟
2. كيف يتأثر خطأ الاكتمال $|\sum \text{IG}_i - (F(x) - F(x'))|$ إذا خُفّض عدد خطوات التكامل من `64` إلى `4`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `integrated_gradients_completeness_check(model, x, baseline, target_class, n_steps)`:
1. كوّن نقاط المسار المستقيم باستخدام نقطة المنتصف $\alpha_k = (k + 0.5) / M$.
2. احسب تدرج مخرج الفئة المستهدفة عبر `torch.autograd.grad` واضرب متوسط التدرجات في `(x - baseline)`.
3. أعد قاموساً يحوي `attributions` و`ig_sum` و`score_delta` و`completeness_abs_error` وتأكد من أنها `< 1e-2`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/dl_diagnostics_and_saliency.py --out /tmp/sdc_t03_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_dl_debugging_interp_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تشغيل بوابة `Overfit-One-Batch` وخطافات `PyTorch` والتأكد من إزالة المقابض بعد الفحص.
- [ ] التحقق من مسلّمة الاكتمال في `Integrated Gradients` وفك تراكب الميزات عبر `SAE`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_dl_debugging_interp_checkpoint.py`](tests/test_dl_debugging_interp_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المتقدم**](../project-fine-tune-benchmark-advanced-model/README.md).

[العودة إلى صفحة المحطة](README.md)
