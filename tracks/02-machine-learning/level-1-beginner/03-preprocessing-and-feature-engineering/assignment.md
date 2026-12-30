# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المعالجة المسبقة وهندسة الخصائص

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء خط `ColumnTransformer` + `Pipeline` متكامل لبيانات جدولية مختلطة، وإثبات إنقاذ إشارة `MNAR` عبر مؤشر الغياب، وتفوق `TargetEncoder` العابر للطيات و`RobustScaler` و`SplineTransformer` الدوري، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_preprocessing_checkpoint.py`](tests/test_preprocessing_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تشخيص `MCAR/MAR/MNAR` وإنقاذ `MNAR`** | ارتباط `MNAR > 0.30` وقفزة `AUC > +0.12` | إثبات أن `SimpleImputer(..., add_indicator=True)` يستعيد إشارة الغياب المفقودة في `MNAR` |
| **إغلاق فجوة `TargetEncoder` داخل الطية** | فجوة العابر للطيات `< 0.08` وتفوق `Val AUC > +0.10` | مقارنة `TargetEncoder(cv=StratifiedKFold(5))` ضد الترميز الساذج داخل الطية على فئات عالية التعددية |
| **مقاومة القيم الشاذة (`RobustScaler`)** | نسبة حفظ `IQR > 10x` مقابل `StandardScaler` | الحفاظ على تشتت المعاملات الطبيعية (`> 0.80`) أمام القيم الشاذة المالية الضخمة |
| **استمرارية `SplineTransformer` الدورية** | فرق `abs(f(0) - f(24)) < 1e-9` وتفوق `AUC > +0.12` | إثبات الاستمرارية التامة عند منتصف الليل والتفوق على الساعة الخطية و`sin/cos` |
| **صمود خط الإنتاج أمام الفئات الجديدة و`NaN`** | `ROC-AUC > 0.80` وصفر قيم `NaN`/`inf` في اختبار الإجهاد | نجاح `build_production_preprocessing_pipeline()` على فئات غير مرئية وصفوف فارغة بالكامل |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/feature_pipeline_transformers.py --out <tmp_path>` دون ترك ملفات زائدة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل فروع `ColumnTransformer` وآليات الغياب (10 دقائق)
افحص [`examples/feature_pipeline_transformers.py`](examples/feature_pipeline_transformers.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يرفع `add_indicator=True` دقة `debt_ratio_mnar` بنحو `+0.20` بينما لا يضيف فائدة لعمود `income_mcar`؟
2. لماذا مررنا `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` إلى `TargetEncoder` بدلاً من تمرير `random_state` مباشرةً؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_periodic_weekday_spline(days, n_knots=5)`:
1. أنشئ عقداً منتظمة على المجال `[0.0, 7.0]` عبر `np.linspace(0.0, 7.0, n_knots).reshape(-1, 1)`.
2. هيّئ `SplineTransformer(n_knots=n_knots, degree=3, knots=knots, extrapolation="periodic", include_bias=False)`.
3. طبّق `fit_transform` على المصفوفة وتحقق رياضياً أن تمثيل اليوم `0.0` (الأحد `00:00`) يطابق تماماً تمثيل اليوم `7.0` (`np.allclose(encoded[0], encoded[-1])`).

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (8 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/feature_pipeline_transformers.py --out /tmp/sdc_t02_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_preprocessing_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين `MCAR` و`MAR` و`MNAR` وتفعيل `add_indicator=True` عند الاقتضاء.
- [ ] بناء `ColumnTransformer` متكامل يدمج `RobustScaler` و`TargetEncoder` العابر للطيات و`SplineTransformer` الدوري.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_preprocessing_checkpoint.py`](tests/test_preprocessing_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
