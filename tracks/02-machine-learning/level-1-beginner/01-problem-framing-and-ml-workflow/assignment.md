# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | صياغة المشكلة وسير عمل تعلّم الآلة

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تفعيل عقد `Pydantic v2` لمنع أعمدة ما بعد النتيجة (`PredictionPointContract`)، واشتقاق عتبة القرار الحساسة للتكلفة $\tau^*$، وإثبات انهيار النموذج المتسرّب في الإنتاج مقارنةً بالنموذج النظيف و`DummyClassifier`، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_problem_framing_checkpoint.py`](tests/test_problem_framing_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **إنفاذ عقد `PredictionPointContract`** | رفض `ValidationError` لأي ميزة بوقت $t > 0$ | التحقق من منع `retention_coupon_issued` والخصائص المتناقضة زمنياً في `ProblemSpec` |
| **صحة دالة التكلفة وعتبة بايز $\tau^*$** | دقة عددية `1e-12` | مطابقة `optimal_probability_threshold()` و`expected_net_value_per_sample()` للمعادلة المغلقة |
| **تفوق النموذج النظيف على `DummyClassifier`** | فرق `PR-AUC > +0.35` وقيمة تجارية صافية موجبة | إثبات جدوى `Pipeline([StandardScaler(), LogisticRegression()])` على خط الأساس |
| **كشف انهيار النموذج المتسرّب في الإنتاج** | تحقق `>= 0.95` وهبوط إنتاجي `>= 0.45` | إثبات أن تصفير خصائص ما بعد النتيجة يُسقط النموذج المتسرّب أسفل النموذج النظيف بوضوح |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/ml_workflow_framing.py --out <tmp_path>` دون ترك ملفات زائدة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص عقد نقطة التنبؤ والأوزان المختطفة (8 دقائق)
افحص [`examples/ml_workflow_framing.py`](examples/ml_workflow_framing.py) وتحقق مما يلي:
1. كيف يكتشف `PredictionPointContract.audit_features()` الأعمدة المتأخرة زمنياً (`minutes_relative_to_prediction > 0`) وكذلك الأعمدة غير المسجلة في السجل؟
2. لماذا يهبط صافي القيمة التجارية للنموذج المتسرّب في الإنتاج إلى نفس خسارة `DummyClassifier` (`-26,949` ريالاً لكل ألف حساب)؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `sweep_business_value_thresholds(y_true, y_prob, cost_model, thresholds)`:
1. احسب `y_pred = (y_prob >= t).astype(int)` لكل عتبة `t` في `thresholds`.
2. استدعِ `cost_model.expected_net_value_per_sample(y_true, y_pred)` لإيجاد العتبة التجريبية التي تعظم صافي القيمة.
3. أرجع قاموساً يضم `best_threshold` و`best_value_sar` و`default_05_value_sar` وتحقق أن العتبة المثلى تتفوق بوضوح على العتبة الافتراضية `0.50`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (7 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/ml_workflow_framing.py --out /tmp/sdc_t02_s01.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_problem_framing_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين هدف الأعمال (`Expected Net Value`) ومقياس النموذج (`PR-AUC` و`Log-Loss`).
- [ ] التحقق من خلو كل ميزة مرشحة من تسرّب ما بعد النتيجة عبر عقد `Pydantic v2`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_problem_framing_checkpoint.py`](tests/test_problem_framing_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
