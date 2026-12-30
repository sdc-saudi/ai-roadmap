# حزمة البداية — `Benchmark 3 models with tuning`

حزمة `Python` معيارية متعددة الملفات (`benchmark_pkg`) لمشروع المستوى المتوسط لإجراء مقارنة معيارية عادلة لثلاث عائلات نماذج (`LogisticRegression` و`RandomForestClassifier` و`LGBMClassifier` المضبوط عبر `Optuna TPE + MedianPruner`) فوق طيّات `StratifiedGroupKFold` متطابقة، متبوعةً بمعايرة الاحتمالات (`CalibratedClassifierCV`) وضبط عتبة التكلفة غير المتماثلة (`TunedThresholdClassifierCV`) وتفسير `TreeSHAP` الدقيق وتشخيص شرائح الخطأ بعقد `Pydantic v2`.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`numpy` و`pandas` و`scikit-learn` و`lightgbm` و`optuna` و`shap` و`pydantic`) ومجموعة التطوير `dev` (`PEP 735`).
- `benchmark_pkg/dataset.py` — مولّد بيانات مختلة (`~4%` إيجابي، `2,000` صف، `400` كيان) مع فصل صارم للكيانات بين `train_val` و`locked test`.
- `benchmark_pkg/models_and_hpo.py` — مقارنة العائلات الثلاث على نفس طيّات `StratifiedGroupKFold` وضبط `LightGBM` عبر `Optuna`.
- `benchmark_pkg/calibration_and_threshold.py` — معايرة `sigmoid` ضد `isotonic` وضبط عتبة التكلفة عبر `TunedThresholdClassifierCV` دون تسرّب.
- `benchmark_pkg/explain_and_slice.py` — `shap.TreeExplainer` الدقيق وتقرير شرائح الخطأ `BenchmarkReport`.
- `benchmark_pkg/run_benchmark.py` — سكربت التشغيل الموحّد من الطرفية.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 benchmark_pkg/run_benchmark.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف عائلة رابعة (`HistGradientBoostingClassifier` أو `CatBoost`) على نفس بصمة طيّات `StratifiedGroupKFold` وقارنها في لوحة الترتيب.
2. أضف قيداً رتيباً (`monotone_constraints`) إلى `LGBMClassifier` على ميزة `past_due_count` وتحقق من ثباته عبر منحنيات `ICE`.
3. أضف تصدير تقرير `JSON` كامل من `BenchmarkReport.model_dump_json(indent=2)` لربطه بخط `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
