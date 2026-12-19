# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التفاضل والتدرجات والتحسين

> **المدة المقترحة:** 35 دقيقة · **المجموعة:** الأساس الرياضي للذكاء الاصطناعي (`Mathematical Foundations for AI`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنفيذ فحص التدرجات بالفروق المنتهية المتمركزة (`Centered Gradcheck`) على انتشار خلفي حقيقي لشبكة عصبية، وتشخيص نقاط السرج، ومقارنة `SGD` و`Momentum` و`AdamW` (بتناقص الأوزان المفصول)، واجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_calculus_checkpoint.py`](tests/test_calculus_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **فحص التدرجات على `2-Layer MLP`** | `relative_error < 1e-7` | تطابق الانتشار الخلفي التحليلي (`two_layer_mlp_loss_and_grad`) مع الفروق المتمركزة في `gradcheck()` |
| **كشف التدرج المعيب آلياً** | `passed is False` و`relative_error > 0.1` | قدرة `gradcheck()` على فضح خطأ إشارة أو معامل مفقود فوراً |
| **تشخيص نقطة السرج (`Saddle Point`)** | $\nabla f(0,0) = \mathbf{0}$ مع انحناء موجب وسالب | إثبات انعدام التدرج عند الأصل مع وجود اتجاه هبوط ($f(0, 0.5) < 0$) واتجاه صعود ($f(0.5, 0) > 0$) |
| **تفوّق `Momentum` و`AdamW` على `SGD`** | خسارة نهائية أقل بكثير على $\kappa = 60$ | تفوّق `Momentum` و`AdamW` (`< 5e-3`) على `SGD` المتعرج خلال `80` خطوة |
| **تناقص الأوزان المفصول في `AdamW`** | تطابق $w_0 (1 - \eta\lambda)^T$ بدقة `1e-12` | إثبات تطبيق `weight_decay` مفصولاً حتى عندما يكون تدرج البيانات صفراً |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/optimization_lab.py --out <tmp_path>` بواجهة `Agg` وعدم ترك أي PNG عند التشغيل الافتراضي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تشريح الانتشار الخلفي ومعادلة `AdamW` (10 دقائق)
افحص [`examples/optimization_lab.py`](examples/optimization_lab.py) وأجب عن النقاط التالية بدقة:
1. كيف يظهر حد مشتقة دالة التنشيط $\tanh'(z) = 1 - \tanh^2(z)$ داخل `two_layer_mlp_loss_and_grad()`؟
2. لماذا يتعرج `SGD` بعنف عند `lr = 0.030` على وادٍ رقم شرطه $\kappa = 60$؟ وماذا يحدث إذا رفعت `lr` إلى `0.036` (أعلى من $2/\kappa \approx 0.0333$)؟
3. كيف يختلف سلوك `weight_decay` في فرع `adamw` عن فرع `sgd`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `logistic_loss_and_grad(w, x_mat, y_bin, l2_reg=0.05)`:
1. احسب التنبؤات الاحتمالية المستقرة عددياً $\hat{p} = \sigma(\mathbf{X}\mathbf{w})$ وخسارة الانتروبي المتقاطع الثنائية مضافاً إليها التنظيم $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$.
2. اشتق واحسب التدرج التحليلي $\nabla_{\mathbf{w}}\mathcal{L} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}) + \lambda\mathbf{w}$.
3. مرّر دالتك إلى `opt_mod.gradcheck(...)` للتأكد أن الخطأ النسبي أقل من `1e-7`، ثم شغّل `opt_mod.run_optimizer(..., method="adamw")` للتحقق من انخفاض الخسارة.
4. تأكد من اختفاء رسالة `[Learner TODO Pending]` ونجاح تحققات `assert`.

### المهمة 3 — اختبار خيار `--out` وتشغيل بوابة `pytest` الآلية (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/optimization_lab.py --out /tmp/sdc_opt.png
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_calculus_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال إلى الوحدة 13

- [ ] فهم الانتشار الخلفي كسلسلة ضرب متجه في مصفوفة ياكوبي (`VJP`) والتحقق منه عبر `gradcheck`.
- [ ] التمييز العملي بين النهاية الصغرى ونقطة السرج وأثر رقم الشرط $\kappa$ على اختيار المحسّن.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] اجتياز جميع اختبارات [`tests/test_calculus_checkpoint.py`](tests/test_calculus_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
