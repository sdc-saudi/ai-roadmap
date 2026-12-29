# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الاختبارات وقابلية التكرار (`Testing and Reproducibility`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من هرم اختبارات تعلّم الآلة ذي الطبقات الأربع باستخدام `Pandera` و`scikit-learn` و`skl2onnx` و`onnxruntime` و`pandas` و`numpy` و`pydantic`: فرض عقود البيانات الصارمة، وإثبات قابلية التكرار (`SHA-256`) والتكافؤ العددي مع `ONNX` (`atol=1e-5`)، وكشف تسرّب خاصية `region` حقيقياً في النموذج المُسرِّب مقابل اجتياز النموذج العادل للثبات والرتابة الاتجاهية، وتوثيق حدود الحتمية بين `CPU` و`GPU/cuDNN`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_ml_pyramid_checkpoint.py`](tests/test_ml_pyramid_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عقود البيانات (`Pandera`)** | رفض الانجراف والقيم الفارغة والفئات الباطلة | فشل `validate_feature_batch()` عند غياب/زيادة عمود أو وجود `NaN`/`Inf` أو منطقة غير مسموحة أو قيمة خارج النطاق |
| **الحتمية وبصمة `ONNX`** | `sha_run1 == sha_run2 != sha_seed99` | تدريب وتصدير `ColumnTransformer + LogisticRegression` مرتين ببذرة `42` وتغيّر البصمة ببذرة `99` |
| **التكافؤ العددي `sklearn` مقابل `ORT`** | `atol=1e-5` وتطابق تصنيف `100%` | التحقق من التكافؤ لكل من النموذج المُسرِّب (`OneHotEncoder`) والنموذج العادل (`drop`) |
| **كشف التسرّب الحقيقي (`Invariance`)** | فشل المُسرِّب (`> 0.05`) ونجاح المصحّح (`<= 1e-6`) | إثبات أن تغيير `region` يغيّر الاحتمال فعلياً في النموذج المُسرِّب ولا يؤثر في النموذج العادل |
| **الرتابة الاتجاهية والشرائح** | تزايد صارم + دقة شرائح `>= 0.75` | ارتفاع احتمال التعثّر رتيباً بزيادة `debt_ratio` و`late_payments` وتوازن دقة المناطق |
| **حدود حتمية `CPU` مقابل `CUDA`** | عقد `Pydantic v2` واضح للبيئتين | تطابق بت-ببت على `CPU` مقابل تسامح عددي و`CUBLAS_WORKSPACE_CONFIG=:4096:8` على `CUDA` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تدقيق عقد `Pandera` وكشف الانجراف (10 دقائق)
راجع `build_feature_contract()` في [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) وتحقق من دور `strict=True` و`lazy=True` في جمع كل أخطاء المخطط دفعة واحدة (`SchemaErrors`) بدلاً من التوقف عند أول خلل فقط.

### المهمة 2 — مقارنة النموذج المُسرِّب بالنموذج المصحّح (10 دقائق)
شغّل [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) وقارن مخرجات `invariance_leaky` ومخرجات `invariance_fixed`:
1. لاحظ أن `region` دخلت فعلياً عبر `OneHotEncoder` في النموذج المُسرِّب وأنتجت فجوة احتمالات حقيقية بين `riyadh-1` و`dammam-1`.
2. تحقق من أن كلا النموذجين حافظا على التكافؤ العددي مع `ONNX Runtime` ضمن `atol=1e-5`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`audit_credit_utilization_and_slices_challenge`):
1. اختبر الرتابة الاتجاهية على خاصية `credit_utilization` عبر الشبكة `[0.10, 0.30, 0.55, 0.75, 0.95]` على النموذج العادل وتأكد من تزايد الاحتمال صراحةً.
2. أنشئ دفعة بيانات فاسدة تحتوي على `credit_utilization = 1.35` و`region = "abha-1"` وأثبت أن `Pandera` يلتقط الخطأين معاً (`len(exc.failure_cases) >= 2`).

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/ml_test_pyramid.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_pyramid_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال لمشروع المستوى

- [ ] استيعاب دور `Pandera` في منع انجراف المخطط والقيم الفاسدة قبل دخول النموذج.
- [ ] التمييز بين اختبار الثبات المضلل واختبار الثبات الموثّق بحالة تسرّب سلبية حقيقية.
- [ ] التحقق من التكافؤ العددي بين `scikit-learn` و`ONNX Runtime` ومن حدود الحتمية بين `CPU` و`GPU/cuDNN`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_ml_pyramid_checkpoint.py`](tests/test_ml_pyramid_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
