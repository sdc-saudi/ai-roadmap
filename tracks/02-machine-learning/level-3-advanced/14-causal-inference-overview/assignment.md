# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التعلّم الآلي السببي (`AIPW` و`DML` و`CATE/Uplift`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء خط التعلّم الآلي السببي الكامل (`AIPW` مزدوج المتانة ببوتستراب `95% CI` + `Cross-Fitted DML` + مقارنة `T/X/R-Learner` بمقياس `PEHE` ومنحنى `Qini` + فحوص تفنيد `Placebo` و`Random Common Cause`)، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_causal_ml_checkpoint.py`](tests/test_causal_ml_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **استعادة `ATE` عبر `AIPW` و`DML`** | `naive_bias > 8.0` + تغطية `95% CI` لكلا المقدّرين للأثر الحقيقي + خطأ `< 0.60` | إثبات تفوّق المقدّرات المتعامدة مزدوجة المتانة على الفرق الساذج المربك |
| **تدقيق الإيجابية وتوازن الخصائص** | `ESS > 250` لكل مجموعة + انخفاض `max_ipw_smd < 0.45 * max_raw_smd` | التحقق من صحة التداخل وتقليص عدم توازن العوامل المُربِكة |
| **تفوّق نماذج `CATE / Uplift` خارج العينة** | `zero_leakage == True` + `Qini AUUC > 500` + `PEHE(X/R) < PEHE(T)` | إثبات تفوّق الاستهداف التفاضلي على العشوائي وتحسّن `X/R-Learner` على `T-Learner` |
| **فحوص التفنيد (`Refutation Checks`)** | `Placebo` يحتوي الصفر (`abs(ATE) < 0.50`) + `RCC shift < 0.25` | صمود التقدير أمام إضافة خاصية عشوائية وتلاشيه عند تبديل المعالجة |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم اللوحات التشخيصية الثلاث دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تحليل التشويش السببي وفحص التداخل والتفنيد (10 دقائق)
افحص [`examples/causal_ml_dml_uplift.py`](examples/causal_ml_dml_uplift.py) وأجب عملياً عما يلي:
1. لماذا انحرف الفرق الساذج إلى `+18.47` بينما الأثر السببي الحقيقي يساوي `+4.04`؟
2. لماذا حقّق **`X-Learner`** و**`R-Learner`** خطأ `PEHE` أقل بكثير من `T-Learner` على شريحة الاختبار؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_aipw_ate_with_bootstrap(y, t, mu0_oof, mu1_oof, e_oof, clip=0.05, n_bootstrap=200, seed=42)`:
1. قيّد درجات الميل داخل `[clip, 1 - clip]`.
2. احسب متجه درجات التأثير مزدوجة المتانة `psi_aipw` وفق معادلة `AIPW`.
3. احسب المتوسط وفترة ثقة بوتستراب `95%` وأرجع القاموس `{'ate': ..., 'ci_low': ..., 'ci_high': ...}`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/causal_ml_dml_uplift.py --out /tmp/sdc_t02_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_causal_ml_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `AIPW` و`DML` وسبب إلزامية `Cross-Fitting` مع نماذج `LightGBM`.
- [ ] تفسير منحنى `Qini AUUC` ومبرّر اللجوء إلى تجربة `A/B` عند الشك بوجود تشويش سببي غير مقاس.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_causal_ml_checkpoint.py`](tests/test_causal_ml_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 15 — المتانة والعدالة في النماذج**](../15-robustness-and-fairness/README.md).

[العودة إلى صفحة المحطة](README.md)
