# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تعلّم الآلة الجدولي الحديث (`GBDT` والنماذج التأسيسية)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات تفوق فرز فيشر الأصيل للفئات وتوجيه `NaN` الأصيل تحت فقدان `MNAR`، والتحقق من تحقيق **صفر انتهاكات رتابة** عبر `monotone_constraints`، وتطبيق سياسة قرار `Pydantic v2` لحدود `TabPFN v2` واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_modern_tabular_checkpoint.py`](tests/test_modern_tabular_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **فرز فيشر الأصيل مقابل `One-Hot`** | `5` أعمدة مقابل `> 100` عمود + `PR-AUC` أعلى (`> 0.72`) | دقة إحصاء فيشر $G_k/(H_k+\lambda)$ وتفوق `pandas.Categorical` على انفجار `OHE` |
| **توجيه `NaN` الأصيل تحت فقدان `MNAR`** | تفوق `+0.03` في `PR-AUC` وتحسّن `LogLoss > 0.02` | تفوق `LightGBM` و`HistGradientBoosting` على التعويض المتوسط المدمّر |
| **إثبات الرتابة الصارم (`monotone_constraints`)** | `0` انتهاكات في المقيد مقابل `> 0` انقلابات في غير المقيد | اختبار زيادة `debt_to_income_ratio` على كل عينات الاختبار مع حفظ `ROC-AUC > 0.80` |
| **منحنى كفاءة العينات وسياسة `TabPFN v2`** | `N in [120, 300, 800, 2000]` + رفض `TabPFN` عند `N > 50k` أو `SLA < 5ms` | تفوق `LightGBM` عند التوسع وتفعيل قواعد رفض `TabPFNRegimeRequest` |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/modern_tabular_playbook.py --out <tmp_path>` دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل ركائز المحركات الجدولية الحديثة (10 دقائق)
افحص [`examples/modern_tabular_playbook.py`](examples/modern_tabular_playbook.py) وتأكد من فهمك العملي لما يلي:
1. لماذا تفوّق `LightGBM` بفرز فيشر الأصيل على `OneHotEncoder` في كلٍّ من سرعة التدريب (`35 ms` مقابل `114 ms`) و`PR-AUC` (`0.8028` مقابل `0.7642`)؟
2. لماذا أضاع التعويض بالوسيط إشارة الفقدان الائتماني `MNAR` بينما استغلّتها كل من `LightGBM` و`HistGradientBoosting` مباشرةً؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `audit_monotonicity_violations(model, X_df, feature_name, deltas)`:
1. احسب الاحتمالات الأساسية `base_probs = model.predict_proba(X_df)[:, 1]`.
2. لكل إزاحة موجبة `delta` في `deltas` أنشئ نسخة من `X_df` وأضف `delta` إلى العمود `feature_name` ثم احسب الاحتمالات الجديدة `pert_probs`.
3. احسب إجمالي الانتهاكات `pert_probs < base_probs - 1e-12` وأقصى هبوط عكسي `max_drop` وأرجعهما في قاموس واضح.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/modern_tabular_playbook.py --out /tmp/sdc_t02_s06b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_modern_tabular_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب فرز فيشر للفئات والتوجيه الأصيل للقيم المفقودة `MNAR` والقيود الرتيبة الصارمة في `LightGBM`.
- [ ] التمييز الواعي بين نطاقات تفوّق `TabPFN v2 / TabICL` والنطاقات التي تفرض استخدام `LightGBM / CatBoost`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_modern_tabular_checkpoint.py`](tests/test_modern_tabular_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 07 — ضبط المعاملات الفائقة والتحقق المتقاطع**](../07-hyperparameter-tuning-and-cv/README.md).

[العودة إلى صفحة المحطة](README.md)
