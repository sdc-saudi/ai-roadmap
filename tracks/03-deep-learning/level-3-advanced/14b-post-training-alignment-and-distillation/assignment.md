# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | محاذاة ما بعد التدريب والتقطير (`SFT` و`DPO` و`GRPO` و`KD`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات تصفير تدرجات رموز الطلب في `SFT` عبر `ignore_index=-100`، وتطبيق خسارة `DPO` الدقيقة والتحقق من خسارة الخطوة صفر ($\ln 2$) وصعود هامش المكافأة، وتشغيل `GRPO` بدون ناقد مع مزايا مجموعات صفرية المتوسط وأحادية التباين، وتقطير نموذج معلم إلى طالب أصغر بنسبة `15x+` يتفوق على التدريب من الصفر، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_post_training_kd_checkpoint.py`](tests/test_post_training_kd_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **إخفاء الطلب في `SFT` (`-100`)** | `prompt_grad == 0.0` و`comp_grad > 1e-4` وهبوط `NLL` | عدم تسرب أي تدرج إلى رموز الطلب وتدرّب السياسة على الإجابة فقط |
| **دقة `DPO` وهامش المكافأة الضمني** | `step0_loss == ln(2)` و`ref_drift == 0.0` و`margin > 1.5` | سلامة معادلة `DPO` وثبات $\pi_{\text{ref}}$ وبلوغ دقة تفضيل `>= 90%` |
| **تطبيع مزايا `GRPO` ورفع المكافأة** | `abs(mean(A)) < 1e-5` و`std(A) ~ 1.0` و`KL >= 0` | سلامة التطبيع داخل المجموعة ورفع المكافأة القابلة للتحقق بلا شبكة ناقد |
| **تفوّق تقطير اللوجيتات والميزات (`KD`)** | ضغط `>= 15x` وتفوّق `Student+KD` بأكثر من `+5 pp` على `Scratch` | فاعلية $\alpha\tau^2 D_{\text{KL}} + \gamma\|h_T - W_{\text{proj}} h_S\|_2^2$ |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (هامش `DPO` + مكافأة `GRPO` + مقارنة `KD`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة معادلات `SFT` و`DPO` و`GRPO` و`KD` (10 دقائق)
افحص [`examples/post_training_and_distillation.py`](examples/post_training_and_distillation.py) وأجب عملياً عما يلي:
1. لماذا تساوي خسارة `DPO` عند الخطوة صفر القيمة $\ln(2) \approx 0.69315$ بالضبط مهما كانت قيمة $\beta$؟
2. لماذا يستخدم `GRPO` مقدّر `Schulman k3` ($\exp(\Delta) - \Delta - 1$) بدلاً من الفرق البسيط $(\log\pi_\theta - \log\pi_{\text{ref}})$ الذي قد يصبح سالباً على عينات مفردة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_dpo_and_kd_step_scalars(...)`:
1. احسب خسارة `DPO` وهامش المكافأة الضمني $\beta((\pi_w - \text{ref}_w) - (\pi_l - \text{ref}_l))$ من متجهات لوغاريتم الاحتمالات.
2. احسب حد تقطير اللوجيتات الموزون بدرجة الحرارة $\tau^2 D_{\text{KL}}(p_\tau^{(T)} \| p_\tau^{(S)})$ بين لوجيتات المعلم والطالب.
3. تحقق من أن خسارة `DPO` عند التساوي تساوي `math.log(2)` وأن `KL` التقطير يساوي `0.0` عند تطابق اللوجيتات.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/post_training_and_distillation.py --out /tmp/sdc_t03_s14b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_post_training_kd_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] إثبات تصفير تدرج رموز الطلب عبر `ignore_index=-100` في `SFT`.
- [ ] التحقق من صعود هامش `DPO` ومكافأة `GRPO` القابلة للتحقق وتفوّق الطالب المقطّر على التدريب من الصفر.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_post_training_kd_checkpoint.py`](tests/test_post_training_kd_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 15 — تشخيص الأخطاء وقابلية التفسير العميقة**](../15-debugging-and-interpretability/README.md).

[العودة إلى صفحة المحطة](README.md)
