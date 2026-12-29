# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | البيانات غير المتوازنة ومعايرة الاحتمالات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تشخيص تشوّه اللوغ-أودز في إعادة المعاينة على بيانات احتيال بنسبة `~2%` (`4,000` صف)، وإعادة معايرة الاحتمالات عبر `CalibratedClassifierCV` (`Platt` ضد `Isotonic`) مع تفكيك `Brier` و`ECE`، وضبط عتبة التكلفة عبر `TunedThresholdClassifierCV` دون تسرّب للاختبار المقفل، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_imbalanced_calibration_checkpoint.py`](tests/test_imbalanced_calibration_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تطابق نسبة الاختلال وتشوّه اللوغ-أودز** | `N = 4,000` + نسبة إيجابية `1.5% – 2.6%` + إزاحة تجريبية `> +1.5` | تطابق النسبة `~2%` في جميع الشرائح وإثبات تشوّه احتمالات `SMOTE` و`class_weight` |
| **متطابقة تفكيك `Brier` (`Murphy`)** | `murphy_identity_error < 1e-12` لجميع النماذج | تطابق $\text{Brier}_{\text{binned}} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$ |
| **إصلاح المعايرة على الاختبار المقفل** | `Platt Brier < Weighted & SMOTE` + `Platt ECE < 0.025` | إثبات انخفاض خطأ المعايرة ومطابقة متوسط الاحتمالات للنسبة الحقيقية `~2%` |
| **ضبط عتبة التكلفة دون تسرّب** | `tuned_cv_threshold < 0.30` + خفض التكلفة `> 20%` على `Locked Test` | تشغيل `TunedThresholdClassifierCV` على `Train+Val` فقط وخفض تكلفة الاختبار المقفل |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم مخططات الموثوقية ومنحنى التكلفة دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — تحليل إزاحة اللوغ-أودز وتفكيك `Brier` (10 دقائق)
افحص [`examples/imbalanced_calibration.py`](examples/imbalanced_calibration.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يقفز متوسط الاحتمالات المتنبأ بها في نموذج `SMOTE (50/50)` و`class_weight="balanced"` بعيداً عن النسبة الفعلية `~2%`؟
2. كيف يضمن `TunedThresholdClassifierCV` فصل اختيار العتبة عن الاختبار المقفل (`Locked Test`) مقارنةً بضبط العتبة على نفس شريحة التقييم؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_ece_and_bayes_threshold(y_true, y_prob, cost_fp, cost_fn, n_bins=10)`:
1. احسب `ECE` عبر `n_bins` شريحة متساوية العرض في المجال `[0, 1]`.
2. احسب عتبة بايز النظرية المثلى $\tau_{\text{Bayes}} = \frac{C_{FP}}{C_{FP} + C_{FN}}$.
3. أرجع قاموساً يحوي `ece` و`bayes_threshold` و`expected_cost_at_bayes`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/imbalanced_calibration.py --out /tmp/sdc_t02_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_imbalanced_calibration_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تفسير سبب تدمير `SMOTE` و`class_weight="balanced"` لمعايرة الاحتمالات وتطبيق `CalibratedClassifierCV`.
- [ ] حساب تفكيك `Brier` (`Reliability - Resolution + Uncertainty`) و`ECE` وضبط العتبة عبر `TunedThresholdClassifierCV` دون تسرّب.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_imbalanced_calibration_checkpoint.py`](tests/test_imbalanced_calibration_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 10 — قابلية التفسير وتحليل الأخطاء**](../10-explainability-and-error-analysis/README.md).

[العودة إلى صفحة المحطة](README.md)
