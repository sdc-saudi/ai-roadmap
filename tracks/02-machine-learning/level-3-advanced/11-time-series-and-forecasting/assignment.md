# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | السلاسل الزمنية والتنبؤ

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء خط تنبؤ شامل متعدد السلاسل (`12` سلسلة × `240` يوماً = `2,880` صفاً) عبر `Global LightGBM` النقطي والكمّي (`q10/q50/q90`) مع مقياس `Hyndman MASE` الحقيقي والتحقق المتدحرج عبر الزمن واختبار انعدام تسرّب المستقبل، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_time_series_checkpoint.py`](tests/test_time_series_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حجم اللوحة وانعدام تسرب المستقبل** | `2,880` صف (`12 × 240`) + `max_abs_feature_diff == 0.0` عند اضطراب المستقبل بمقدار `+10,000` | إثبات سببية جميع ميزات `shift(horizon)` والنوافذ المتحركة عبر `4` نقاط قطع |
| **صحة `Hyndman MASE` وتمييزه عن `RelMAE`** | دقة تحليلية `< 1e-12` + اختلاف `SeasonalNaive MASE` عن `1.000` | تثبيت استخدام مقياس الخطأ الموسمي داخل عينة التدريب وإزالة خطأ `RelMAE` |
| **تفوّق `Global LightGBM` على خطوط الأساس** | `GlobalLightGBM MASE < HoltWinters < SeasonalNaive` + `MASE < 0.65` | الاستفادة من العروض والعطل والتأخيرات عبر جميع السلاسل معاً |
| **التنبؤ الاحتمالي (`q10/q50/q90`)** | خفض `Pinball Loss` بأكثر من `35%` مقابل خط الأساس + تغطية `80%` بين `65%` و`92%` | توليد فترات تنبؤ كمّية دقيقة غير متقاطعة عبر نوافذ التحقق المتدحرج |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم المروحة الاحتمالية ومقارنة السلاسل دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة الميزات السببية وفحص التسرب (10 دقائق)
افحص [`examples/timeseries_forecasting.py`](examples/timeseries_forecasting.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يجب تمرير `y.shift(horizon)` قبل حساب `rolling(7).mean()` عند التنبؤ المباشر لأفق `14` يوماً؟
2. كيف يكتشف اختبار الاضطراب (`audit_zero_future_leakage`) أي تسرّب مستقبلي فور حدوثه؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_hyndman_mase_and_pinball(y_train, y_true, y_pred, q10, q90, season_length=7)`:
1. احسب مقام `Hyndman MASE` من فروق التدريب الموسمية `np.mean(np.abs(y_train[season_length:] - y_train[:-season_length]))`.
2. احسب `mase` و`pinball_q10` و`pinball_q90` و`interval_coverage` للنطاق `[q10, q90]`.
3. أرجع قاموساً يضم المؤشرات الأربعة.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/timeseries_forecasting.py --out /tmp/sdc_t02_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_time_series_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز الرياضي والعملي بين `Hyndman MASE` الحقيقي و`RelMAE` و`sMAPE` وخسارة `Pinball`.
- [ ] بناء ميزات سببية خالية من تسرب المستقبل وتنفيذ التحقق المتدحرج عبر الزمن.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_time_series_checkpoint.py`](tests/test_time_series_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 12 — أنظمة التوصية**](../12-recommender-systems/README.md).

[العودة إلى صفحة المحطة](README.md)
