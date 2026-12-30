# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المعماريات التوليدية (`VAE` و`Rectified Flow` و`DDPM`)

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء `VariationalAutoencoder` حقيقي في `PyTorch` لإثبات تدفق التدرجات عبر حيلة إعادة التموضع، ومقارنة **انهيار التوزيع اللاحق (`Posterior Collapse`)** بآلية `KL-Warmup + Free-Bits`، وتدريب نموذج **مطابقة التدفق المستقيم (`Rectified Flow`)** مع تكامل `Euler ODE` وجدولي `DDPM` الخطي وجيب التمام، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_generative_architectures_checkpoint.py`](tests/test_generative_architectures_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تدرجات إعادة التموضع و`KL` الصفري** | `abs(KL(N(0,I))) < 1e-10` و`mu_grad > 0.1` و`logvar_grad > 0.05` | صحة الصيغة التحليلية لمعامل `KL` وتدفق الانتشار العكسي إلى $\mu$ و$\log\sigma^2$ |
| **تشخيص `Posterior Collapse` مقابل `Warmup+FB`** | الانهيار: `KL < 0.10` و`active=0`؛ الإحماء: `active >= 2` و`MSE < 0.25` | إثبات كمي لانهيار التوزيع اللاحق تحت $\beta$ المرتفع وإنقاذه عبر `KL-Warmup + Free-Bits` |
| **حفظ التباين في جداول ضوضاء `DDPM`** | `abs(signal^2 + noise^2 - 1.0) < 1e-12` وتناقص $\bar{\alpha}_t$ | سلامة جدولي `Linear` و`Cosine` ومعادلة الانتشار الأمامي |
| **جودة توليد `Rectified Flow` عبر `Euler ODE`** | `mode_hit >= 75%` وتغطية `4/4` أنماط و`mean_err < 0.45` | مطابقة العينات المولّدة لعزوم البيانات وتفوق `16` خطوة على خطوة واحدة |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (انهيار `VAE` مقابل الإحماء + جداول `DDPM` + مسارات `ODE`) |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — مراجعة `VAE` و`Rectified Flow` (10 دقائق)
افحص [`examples/vae_and_diffusion_basics.py`](examples/vae_and_diffusion_basics.py) وأجب عملياً عما يلي:
1. لماذا انخفض عدد الوحدات الكامنة النشطة إلى `0` في حالة `collapse_beta = 8.0` بينما احتفظت حالة `KL-Warmup + Free-Bits` بوحدات نشطة وخطأ إعادة بناء منخفض جداً؟
2. لماذا تفشل خطوة `Euler` واحدة في الوصول إلى مراكز الأنماط الأربعة بينما تنجح `16` خطوة في تغطية الأنماط الأربعة كافة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `ddpm_snr_and_x0_estimate(x_t, eps_pred, alpha_bar_t)`:
1. احسب معامل الإشارة $\sqrt{\bar{\alpha}_t}$ ومعامل الضوضاء $\sqrt{1 - \bar{\alpha}_t}$ ونسبة الإشارة إلى الضوضاء $\operatorname{SNR}(t) = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}$.
2. أعد تقدير العينة النظيفة عبر صيغة الإزالة المباشرة: $\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}$.
3. تحقق من استعادة $x_0$ بدقة `< 1e-6` عند تمرير الضوضاء الحقيقية $\hat{\epsilon} = \epsilon$.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/vae_and_diffusion_basics.py --out /tmp/sdc_t03_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_generative_architectures_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تفسير **انهيار التوزيع اللاحق (`Posterior Collapse`)** وقياس أثر `KL-Warmup + Free-Bits` على الوحدات الكامنة النشطة.
- [ ] التمييز الرياضي والعملي بين جدولة ضوضاء `DDPM` ومسار السرعة المستقيم في `Rectified Flow`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_generative_architectures_checkpoint.py`](tests/test_generative_architectures_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 12 — تعلّم التمثيلات والتعلّم التبايني**](../12-representation-and-contrastive-learning/README.md).

[العودة إلى صفحة المحطة](README.md)
