# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | ضبط المعاملات الفائقة والتحقق المتقاطع

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** مقارنة `GridSearchCV` و`RandomizedSearchCV` و`HalvingRandomSearchCV` و`Optuna TPE + MedianPruner` فوق خط أنابيب خالٍ من التسرب، وتطبيق التحقق المتداخل (`Nested CV`) لقياس تفاؤل لعنة الفائز، واستخراج جبهة باريتو متعددة الأهداف، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_hpo_nested_cv_checkpoint.py`](tests/test_hpo_nested_cv_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مقارنة إستراتيجيات الضبط الأربع** | `CV PR-AUC > 0.65` و`Test PR-AUC > 0.50` لجميع المحركات | تشغيل `Grid` و`Random` و`HalvingRandom` و`Optuna TPE+MedianPruner` فوق `Pipeline + LGBM` |
| **التحقق المتداخل (`Nested CV`) ولعنة الفائز** | `4` طيّات خارجية + `Outer PR-AUC > 0.60` + `WC Δ > 0.005` | مطابقة صيغة $\Delta_{\text{optimism}} = \bar{S}_{\text{inner}} - \bar{S}_{\text{outer}}$ وإثبات التفاؤل الموجب في البحث المكثف |
| **عدم سيادة جبهة باريتو (`Pareto Front`)** | `>= 2` حلول مثلى غير مسوّدة + رتابة `PR-AUC` مع التعقيد | التحقق الرياضي من عدم وجود أي تجربة في الدراسة تسود أياً من نقاط جبهة باريتو |
| **التحقق من عقد الميزانية (`Pydantic v2`)** | رفض `outer_folds < 3` و`n_optuna_trials < 6` | منع إعدادات التحقق الضعيفة عبر `HPOBudgetConfig` |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/cv_and_tuning.py --out <tmp_path>` دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — تحليل فجوة التفاؤل وجبهة باريتو (10 دقائق)
افحص [`examples/cv_and_tuning.py`](examples/cv_and_tuning.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يضع المثال `SimpleImputer` و`LGBMClassifier` داخل `Pipeline` واحد قبل تمريره إلى `GridSearchCV` و`Optuna`؟
2. كيف يختصر `MedianPruner` زمن التجارب الضعيفة بعد أول طيّة تحقق داخلية دون التأثير في جودة التجارب الواعدة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `extract_pareto_front(candidates)`:
1. تستقبل الدالة قائمة قواميس يحوي كلٌّ منها `name` و`pr_auc` (تعظيم) و`latency_ms` (تقليل).
2. استبعد أي مرشح يسوده مرشح آخر يحقق `pr_auc >=` و`latency_ms <=` مع تفوق صارم في أحد الهدفين على الأقل.
3. أرجع النقاط المثلى غير المسوّدة مرتّبة تصاعدياً حسب `latency_ms`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/cv_and_tuning.py --out /tmp/sdc_t02_s07.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_hpo_nested_cv_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `GridSearchCV` و`RandomizedSearchCV` و`HalvingRandomSearchCV` و`Optuna TPE + MedianPruner`.
- [ ] حساب فجوة تفاؤل لعنة الفائز في `Nested CV` واستخراج جبهة باريتو متعددة الأهداف (`PR-AUC` مقابل الكمون).
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_hpo_nested_cv_checkpoint.py`](tests/test_hpo_nested_cv_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 08 — التعلّم غير الخاضع للإشراف**](../08-unsupervised-learning/README.md).

[العودة إلى صفحة المحطة](README.md)
