# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تقدير عدم اليقين والتنبؤ التوافقي

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء مختبر التنبؤ التوافقي الكامل عبر `MAPIE v1` و`LightGBM` على تقسيم `Train / Cal / Test` منعدم التسرب، وإثبات تكيّفية `CQR` مقارنةً بأسلوب `Split Conformal` وتغطية مجموعات `LAC/APS` واستعادة `Mondrian` لتغطية الشرائح، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_conformal_prediction_checkpoint.py`](tests/test_conformal_prediction_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عزل المعايرة وتطابق الكمّي الدقيق** | `zero_leakage == True` + `exact_vs_mapie_max_diff < 1e-9` | انعدام تقاطع `Train / Cal / Test` ومطابقة `ceil((n+1)(1-alpha))/n` مع `MAPIE v1` |
| **تكيّفية `CQR` مقابل `Split Conformal`** | تغطية الاثنين `>= 0.90` + `CQR low-noise < 0.72 * Split` + `CQR mean < Split mean` | إثبات تضييق الفترات في المناطق الهادئة وتوسيعها في المناطق المتقلّبة مع ضمان التغطية |
| **مجموعات التصنيف `LAC` و`APS`** | تغطية `>= 0.90` + `confident_singleton > 80%` + توسّع واضح عند الحدود الملتبسة | إنتاج قرارات أحادية واثقة في القلب ومجموعات امتناع متعددة على الحدود الغامضة |
| **استعادة تغطية موندريان الشرائحية** | هبوط الهامشي على الأقلية المتقلّبة (`< 0.75`) ثم استعادة موندريان لكلا المجموعتين `>= 0.90` | إثبات خطورة التغطية الهامشية وحدها وفاعلية كمّيات موندريان المستقلة لكل شريحة |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم المقارنات الثلاث دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل فجوة التغطية الهامشية مقابل الشرطية (10 دقائق)
افحص [`examples/conformal_prediction_lab.py`](examples/conformal_prediction_lab.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يطابق `np.quantile(scores, ceil((n+1)*(1-alpha))/n, method="inverted_cdf")` مخرجات `MAPIE v1` بدقة آلة (`0.00e+00`)؟
2. لماذا تنخفض تغطية `Split Conformal` الهامشي على الشريحة المتقلّبة (`Group 1`) إلى `~68%` رغم أن التغطية الكلية تجاوزت `90%`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_mondrian_conformal_intervals(cal_residuals, cal_groups, test_preds, test_groups, alpha=0.10)`:
1. احسب كمّي التنبؤ التوافقي المحدود العينة لكل مجموعة فريدة داخل `cal_groups` على حدة.
2. أنشئ مصفوفتي الحد الأدنى `lo` والحد الأعلى `hi` لكل عينة اختبار وفق كمّي مجموعتها.
3. أرجع قاموساً يضم `quantiles` و`lo` و`hi`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/conformal_prediction_lab.py --out /tmp/sdc_t02_s10b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_conformal_prediction_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] اشتقاق الكمّي التوافقي المحدود العينة وشرح دور شرط القابلية للتبادل ومتى ينكسر.
- [ ] التمييز العملي بين `Split Conformal` و`CQR` و`LAC/APS` و`Mondrian`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_conformal_prediction_checkpoint.py`](tests/test_conformal_prediction_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 11 — السلاسل الزمنية والتنبؤ**](../11-time-series-and-forecasting/README.md).

[العودة إلى صفحة المحطة](README.md)
