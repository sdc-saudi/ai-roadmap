# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تقسيم البيانات ومنع تسرّب البيانات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إنفاذ متراجحة الترتيب الزمني الصارم والتطهير وفجوة الحظر (`<`)، وبناء والتحقق من `PurgedEmbargoedTimeSeriesSplit` ضد مقسّمات `scikit-learn` القياسية، وإثبات تسرّب المعالجة المسبقة كمياً، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_splits_leakage_checkpoint.py`](tests/test_splits_leakage_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **متراجحة الترتيب الزمني والحظر الصارم `<`** | رفض `AssertionError` عند التساوي (`max_tr == min_va`) | إغلاق ثغرة تداخل اليوم نفسه والتحقق من $t_{\text{train}}^{\max} + H + \Delta_{\text{embargo}} < t_{\text{val}}^{\min}$ |
| **سلامة طيات `PurgedEmbargoedTimeSeriesSplit`** | جميع الطيات الخمس تجتاز المدقق وتطهّر صفوف الحدود | التحقق من استبعاد صفوف أفق التسمية (`5` أيام) وفاصل الحظر (`3` أيام) دون أخطاء |
| **كشف تضخيم حفظ الكيانات (`Entity Memorization`)** | `StratifiedKFold` أعلى من `StratifiedGroupKFold` بأكثر من `+0.10` | إثبات أن تداخل الكيانات (`> 50` عميلاً مشتركاً) يضخّم `ROC-AUC` مقارنةً بالتقسيم المعزول (`0` تداخل) |
| **إثبات تسرّب المعالجة قبل التقسيم** | تضخيم `AUC > +0.12` وتشويه متوسط التطبيع `> 1.0` | إثبات فشل `.fit(X_all)` قبل `CV` مقارنةً بخط `Pipeline` الآمن |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/leakage_safe_splitter.py --out <tmp_path>` دون ترك ملفات زائدة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص ثغرة اليوم الواحد ونوافذ التطهير والحظر (8 دقائق)
افحص [`examples/leakage_safe_splitter.py`](examples/leakage_safe_splitter.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يُعدّ شرط `max_train_day > min_val_day` ثغرة خطيرة في البيانات التي تحتوي عدة معاملات في اليوم نفسه؟
2. ما الفرق الهندسي بين **نافذة التطهير (`Purge Window`)** الخاصة بأفق التسمية وبين **فجوة الحظر (`Embargo Gap`)**؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `audit_all_cv_folds(df, splits, *, check_groups, check_time, label_horizon_days, embargo_days)`:
1. مرّ على كل زوج `(train_idx, val_idx)` في `splits` واستدعِ `splitter_mod.assert_strict_split_invariants(...)`.
2. اجمع تقارير الطيات وأرجع ملخصاً يضم `n_folds` و`max_shared_entities` و`min_temporal_gap_days` و`all_passed`.
3. اختبر الدالة على طيات `StratifiedGroupKFold` وطيات `PurgedEmbargoedTimeSeriesSplit` وتأكد من نجاح جميع التحققات.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (7 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/leakage_safe_splitter.py --out /tmp/sdc_t02_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_splits_leakage_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز الواضح بين `StratifiedKFold` و`StratifiedGroupKFold` و`PurgedEmbargoedTimeSeriesSplit`.
- [ ] التحقق الدائم من عدم استدعاء `.fit()` لأي محوّل معالجة أو اختيار خصائص خارج `Pipeline` قبل التقسيم.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_splits_leakage_checkpoint.py`](tests/test_splits_leakage_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
