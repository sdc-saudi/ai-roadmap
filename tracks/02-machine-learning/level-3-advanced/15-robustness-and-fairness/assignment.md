# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المتانة والعدالة في النماذج

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء مختبر تدقيق العدالة عبر `Fairlearn` (`MetricFrame` و`ThresholdOptimizer` على شريحة `cal` منفصلة) وإثبات مقايضة الاستحالة لكلاينبرغ-شولديكوفا وتشغيل حزمة إجهاد المتانة (ضوضاء غاوسية وانزياح وفقدان `15%/30%`)، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_robustness_fairness_checkpoint.py`](tests/test_robustness_fairness_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عزل التقسيم الثلاثي وتفاوت معدلات الأساس** | `zero_leakage == True` + `train/cal/test = 1500/750/750` + فرق أساس `> 0.15` | انعدام تسرّب المعايرة إلى الاختبار وتوفر شرط مبرهنة الاستحالة |
| **فاعلية `ThresholdOptimizer` دون تسرّب** | `raw EOD > 0.15` ثم `mitigated EOD < 0.08` وبكلفة دقة `< 0.05` | خفض حقيقي للفجوة على شريحة `test` المقفلة بعد الملاءمة على `cal` فقط |
| **إثبات مقايضة كلاينبرغ-شولديكوفا** | `mitigated ppv_gap > raw ppv_gap` | التحقق التجريبي من اتساع فجوة `PPV` عند فرض `Equalized Odds` تحت معدلات أساس مختلفة |
| **حزمة إجهاد المتانة الثلاثية** | تصاعد رتيب لمعدل `flip_rate` مع الضوضاء + هبوط `PR-AUC` عند `30% NaN` + انقلاب تحت الانزياح | قياس هشاشة `LGBMClassifier` و`LogisticRegression` تحت الضوضاء والفقدان والانزياح |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم المقارنات الثلاث دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل فشل الإخفاء ومقايضة الاستحالة (10 دقائق)
افحص [`examples/robustness_and_fairness.py`](examples/robustness_and_fairness.py) وأجب عملياً عما يلي:
1. لماذا أنتج `LGBMClassifier` فجوة `EOD = 0.209` على شريحة الاختبار رغم عدم وجود عمود `group` ضمن ميزات التدريب؟
2. لماذا ارتفعت فجوة `PPV` من `0.116` إلى `0.158` بعد خفض `EOD` إلى `0.052` باستخدام `ThresholdOptimizer`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_disaggregated_fairness_audit(y_true, y_pred, groups)`:
1. احسب `MetricFrame` لمعدلات القبول و`TPR` و`FPR` و`PPV` لكل مجموعة داخل `groups`.
2. احسب `demographic_parity_difference` و`equalized_odds_difference` عبر `fairlearn.metrics`.
3. أرجع قاموساً يضم `dpd` و`eod` و`by_group`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/robustness_and_fairness.py --out /tmp/sdc_t02_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_robustness_fairness_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `Demographic Parity` و`Equal Opportunity` و`Equalized Odds` واشتقاق قيد كلاينبرغ-شولديكوفا.
- [ ] توضيح متى يفشل تعديل العتبات اللاحق (`Post-Processing`) ومتى نحتاج إلى إصلاح البيانات أو التخفيف أثناء التدريب.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_robustness_fairness_checkpoint.py`](tests/test_robustness_fairness_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المتقدم**](../project-forecasting-or-recommendation-benchmark/README.md).

[العودة إلى صفحة المحطة](README.md)
