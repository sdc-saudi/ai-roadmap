# حزمة البداية — `Predictive model with leakage-safe split`

حزمة `Python` معيارية (`leakage_safe_pkg`) لمشروع المستوى المبتدئ للتنبؤ بتسرب العملاء عبر تقسيم آمن للكيانات والزمن، وعقد نقطة التنبؤ `PredictionPointContract`، ومعالجة مسبقة خالية من التسرب (`SimpleImputer(add_indicator=True)` و`RobustScaler` و`TargetEncoder` العابر للطيات و`SplineTransformer` الدوري)، مع ضبط عتبة مصفوفة التكلفة على التحقق وتقييمها على شريحة اختبار مستقبلية مقفلة.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`numpy` و`pandas` و`scikit-learn` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- `leakage_safe_pkg/dataset.py` — مولّد البيانات الزمنية متعددة الكيانات (`1,200` صفاً و`150` كياناً) وفخاخ التسرب ما بعد الحدث.
- `leakage_safe_pkg/contracts.py` — عقد `Pydantic v2` (`PredictionPointContract`) ومصفوفة تكلفة الأعمال (`CostMatrixConfig`).
- `leakage_safe_pkg/splitter.py` — `StratifiedGroupKFold` و`PurgedEmbargoedTimeSeriesSplit` وبناء الاختبار المقفل ومدقّق التسرب.
- `leakage_safe_pkg/pipeline.py` — خط `ColumnTransformer` + `Pipeline` لمقارنة `DummyClassifier` و`LogisticRegression` و`HistGradientBoostingClassifier`.
- `run_capstone.py` — سكربت التشغيل الموحّد من الطرفية.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 run_capstone.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف فحصاً زمنياً إضافياً يقارن حساسية أداء `HistGradientBoostingClassifier` عند زيادة فجوة الحظر `embargo_days` من `7` إلى `21` يوماً.
2. اختبر إضافة معايرة احتمالات (`CalibratedClassifierCV`) داخل خط `HistGradientBoostingClassifier` وقارن أثرها على `Brier Score` والتكلفة المتوقّعة.
3. أضف نقطة تصدير تقرير `JSON` لتوثيق نتائج التدقيق الآلي والمقاييس في خط `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
