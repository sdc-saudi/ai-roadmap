# حزمة البداية — `Forecasting or recommendation benchmark`

حزمة `Python` معيارية متعددة الملفات (`l3_benchmark_pkg`) لمشروع المستوى المتقدم لتشغيل مقارنة معيارية مزدوجة خالية من التسرب: مسار تنبؤ يومي متعدد السلاسل (`Global LightGBM` بميزات سببية و`Hyndman MASE` و`sMAPE` وفترات عدم اليقين `MAPIE v1 CQR` مقابل `SeasonalNaive`) ومسار توصية ضمني من مرحلتين (`Sparse Item-CF` و`Implicit ALS` ثم `LGBMRanker` مع بديل البداية الباردة وتحليل تحيز الشعبية)، ومخرجات محكومة بعقد `Pydantic v2` (`L3BenchmarkReport`).

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`numpy` و`pandas` و`scipy` و`scikit-learn` و`lightgbm` و`mapie` و`pydantic`) ومجموعة التطوير `dev` (`PEP 735`).
- `l3_benchmark_pkg/forecasting_bench.py` — لوحة الطلب (`8` سلاسل × `210` يوماً) وتدقيق انعدام تسرب المستقبل و`Global LightGBM` و`Hyndman MASE` و`MAPIE v1 CQR`.
- `l3_benchmark_pkg/recsys_bench.py` — سجل التفاعل الضمني (`200` مستخدم × `100` عنصر) والتقسيم الزمني لكل مستخدم و`Sparse Item-CF` و`Implicit ALS` و`LGBMRanker` ومسار البداية الباردة.
- `l3_benchmark_pkg/run_l3_benchmark.py` — المشغّل الموحّد من الطرفية وإصدار `L3BenchmarkReport`.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 l3_benchmark_pkg/run_l3_benchmark.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف مقارناً ثالثاً في مسار التنبؤ (`Holt-Winters` أو `Ridge` متعدد المتغيرات) وقارن دقة النقطة وعرض فترات `CQR` على أيام الحملات الترويجية مقابل الأيام العادية.
2. أضف ميزة تنويع لاحق (`MMR` أو تخفيض وزن العناصر فائقة الشعبية) بعد `LGBMRanker` وقِس أثرها على `Exposure Gini` مقابل `NDCG@10`.
3. اربط أمر `--json` ببوابة `CI` آلية ترفض أي تحديث يكسر بوابة التسرب أو يرفع `MASE` فوق `0.70`.

---

[العودة إلى صفحة المشروع](../README.md)
