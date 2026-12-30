# الواجب التطبيقي — `Efficient training and pipelines` | التدريب الفعّال وخطوط المعالجة

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المستوى المحترف (`Professional`)
> **الهدف:** قياس تسارع `Polars LazyFrame` أمام `pandas`، وبناء بوابة تحقق تكافؤ `ONNX Runtime` (`< 1e-5`) مع اختبار صف مفقود بالكامل (`All-NaN`)، والتحقق من تسجيل الأثر المعزول في `MLflow 3.x SQLite`.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/modular_ml_pipeline.py`](examples/modular_ml_pipeline.py) مع `--json` ووثّق تسارع `Polars` أمام `pandas` وحجم ملف `.onnx` بالكيلوبايت ونسبة تسارع الإنتاجية بين `batch_size=1` و`batch_size=1024`.
2. **الخطوة 2:** افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة التحدي غير المحلولة (`# TODO`) للتحقق من:
   - تطابق توقعات `sklearn` و`onnxruntime` على مصفوفة اختبار مضاف إليها صف كامل من `np.nan` بحد `max_abs_diff < 1e-5`.
   - حساب تسارع الإنتاجية النسبي بين `batch_size=1` و`batch_size=256`.
3. **الخطوة 3:** أضف وسماً (`tag`) جديداً باسم `pipeline_owner` داخل دالة التسجيل المعزول `log_isolated_mlflow_provenance(...)` وتأكد من قراءته عبر `MlflowClient.get_run(...)` داخل مجلد مؤقت دون إنشاء أي `mlruns/` في جذر المشروع.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] بقاء `feature_parity_max_diff < 1e-6` بين `Polars LazyFrame` و`pandas` وتحقيق تسارع واضح على `60,000` صف.
- [ ] بقاء `train_serve_max_abs_diff < 1e-5` ونجاح الاستدلال على عمود فارغ كلياً وصف مفقود بالكامل دون استثناءات.
- [ ] عدم ظهور أي مجلد `mlruns/` أو ملف `mlflow.db` في جذر المستودع أو داخل مجلد المحطة.
- [ ] اجتياز بوابة الاختبارات الكاملة دون أخطاء أو تحذيرات:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_efficient_pipelines_checkpoint.py
  ```

---

<details>
<summary>تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استعمل `np.vstack([X_test[:20], np.full((1, X_test.shape[1]), np.nan, dtype=np.float32)])` لاختبار الصف الفارغ مع بيانات الاختبار في نداء واحد.
2. مرّر دائماً `tempfile.TemporaryDirectory()` إلى `log_isolated_mlflow_provenance(...)` لضمان عزل قاعدة `SQLite` والمخرجات تماماً.

</details>

---

[العودة إلى صفحة المحطة](README.md)
