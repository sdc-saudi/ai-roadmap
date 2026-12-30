# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مقاييس التقييم وخطوط الأساس

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** مقارنة `DummyClassifier` و`DummyRegressor` أمام نماذج `Pipeline` مدربة على بيانات غير متوازنة (`~5%` إيجابي) عبر المقاييس الخمسة (`PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier` و`MCC`)، وضبط عتبة التكلفة المثلى $\tau^*$ على التحقق وتقييم الوفورات على شريحة الاختبار المغلقة، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_metrics_baselines_checkpoint.py`](tests/test_metrics_baselines_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **كشف فخ `Accuracy` في خط الأساس المرجعي البسيط** | `Acc >= 92%` مع `MCC = 0` و`F1 = 0` و`PR-AUC = prevalence` | إثبات عجز `DummyClassifier(most_frequent)` رغم الدقة المرتفعة الظاهرية |
| **تفوق النماذج المدرّبة في المقاييس الخمسة** | `PR-AUC > 6x Dummy` و`ROC-AUC > 0.88` و`MCC > 0.35` | تفوق `LogisticRegression` و`HistGradientBoosting` في `PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier` و`MCC` |
| **ضبط عتبة التكلفة على `Validation` وتقييمها على `Test`** | `tau* < 0.35` + وفورات `> 1,000 SAR` مقابل `Dummy` و`> 200 SAR` مقابل `0.50` | اختيار $\tau^*$ دون لمس شريحة الاختبار المغلقة وإثبات الوفورات الفعلية عليها |
| **مقارنة خطوط أساس الانحدار وثبات `wMAPE`** | `Ridge R² > 0.78` وخفض `MAE > 55%` + ثبات `wMAPE` مع أصفار | تفوق `Ridge` على `DummyRegressor(median/mean)` وحساب `wMAPE` بلا انقسام على الصفر |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/metrics_and_baselines.py --out <tmp_path>` دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — تحليل مصفوفة الالتباس ومنحنى التكلفة (10 دقائق)
افحص [`examples/metrics_and_baselines.py`](examples/metrics_and_baselines.py) وتأكد من فهمك العملي لما يلي:
1. لماذا حقق `DummyClassifier(most_frequent)` دقة تقارب `95%` بينما كانت قيمة `PR-AUC` مساوية تماماً لنسبة الحالات الإيجابية (`~0.05`) و`MCC = 0.0`؟
2. لماذا هبطت التكلفة المالية على شريحة الاختبار المغلقة عندما استبدلنا العتبة `0.50` بالعتبة $\tau^*$ المضبوطة على شريحة التحقق؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `evaluate_threshold_business_cost(y_true, y_prob, threshold, fp_cost, fn_cost)`:
1. حوّل الاحتمالات إلى تنبؤات ثنائية عند العتبة `threshold`.
2. احسب خلايا **مصفوفة الالتباس** (`tp` و`fp` و`tn` و`fn`) ثم احسب التكلفة الكلية `fp_cost * fp + fn_cost * fn`.
3. أرجع قاموساً يحتوي `total_cost_sar` و`fp` و`fn` و`mcc` وتحقق من أن عتبة منخفضة (`0.08`) توفر تكلفة أعلى بكثير من العتبة `0.50` عند $C_{FN} = 300$ و$C_{FP} = 15$.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/metrics_and_baselines.py --out /tmp/sdc_t02_s05.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_metrics_baselines_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `PR-AUC` و`ROC-AUC` و`LogLoss` و`Brier Score` و`MCC` أمام خطوط الأساس المرجعية البسيطة.
- [ ] ضبط عتبة القرار وفق مصفوفة التكلفة على `Validation` حصراً وتقييمها على `Locked Test`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_metrics_baselines_checkpoint.py`](tests/test_metrics_baselines_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المبتدئ**](../project-predictive-model-leakage-safe-split/README.md).

[العودة إلى صفحة المحطة](README.md)
