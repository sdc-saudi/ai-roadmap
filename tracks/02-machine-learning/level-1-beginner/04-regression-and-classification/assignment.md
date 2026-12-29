# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الانحدار والتصنيف

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Level 1: Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الرياضي من التدرجات المنتظمة بالفروق المنتهية (`Gradcheck`)، ومقارنة خطوط `Ridge` و`Lasso` و`ElasticNet` و`Softmax LogisticRegression` داخل `StandardScaler Pipeline`، وتشخيص عدم تجانس تباين البواقي، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_regression_classification_checkpoint.py`](tests/test_regression_classification_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التحقق من التدرج المنتظم (`Gradcheck`)** | `max_rel_err < 1e-6` للخطي واللوجستي | تطابق التدرج التحليلي لدالتي `Ridge MSE` و`L2 Logistic` مع الفروق المنتهية المركزية |
| **تتبّع دالة الخسارة المنتظمة الكاملة** | تناقص رتيب + فجوة عقوبة موجبة + تقلّص المعيار | تضمين حدّ التنظيم فعلياً داخل `loss_history` وتناقص معيار الأوزان $\lVert w \rVert_2$ مع زيادة `L2` |
| **مقارنة `Ridge` و`Lasso` و`ElasticNet`** | `Test R² > 0.94` + تصفير `>= 7/10` ضوضاء في `Lasso` | إثبات تصفير `Lasso` و`ElasticNet` لمعاملات الضوضاء بينما يُبقي `Ridge` أوزاناً كثيفة |
| **مسار تناثر `Lasso` عبر $\alpha$** | تصفير `10/10` ميزات ضوضاء عند $\alpha$ العالية | رسم وتتبّع انهيار أوزان الضوضاء نحو الصفر التام داخل `StandardScaler Pipeline` |
| **التصنيف متعدد الفئات `Softmax`** | `4` فئات + `Macro-F1 > 0.90` + خطأ مجموع الاحتمالات `< 1e-12` | عمل `LogisticRegression` متعدد الفئات بدقة ومعايرة صحيحة داخل `Pipeline` |
| **تشخيص عدم تجانس تباين البواقي** | نسبة `Q4/Q1 < 2.2x` للمتجانس و`> 5.0x` لغير المتجانس | كشف شكل القمع (`Heteroscedasticity`) إحصائياً عبر أرباع القيم المتوقّعة |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/linear_and_logistic_gd.py --out <tmp_path>` دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تدقيق دالة الهدف المنتظمة ومسار `Lasso` (12 دقيقة)
افحص [`examples/linear_and_logistic_gd.py`](examples/linear_and_logistic_gd.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يختلف `ridge_gd.loss_history[-1]` عن `ridge_gd.data_loss_history[-1]` بفجوة تساوي $\alpha \|w\|_2^2$ بالضبط، وما الخطر عند حذف هذه العقوبة من التسجيل؟
2. قارن عدد ميزات الضوضاء التي أصبحت تساوي `0.0` بالضبط بين `Ridge` و`Lasso` و`ElasticNet`؛ لماذا يحتفظ `ElasticNet` بتوازن أفضل عند وجود زوج الميزات المترابطة (`vcpu_cores` و`ram_gb`)؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `stable_softmax_cross_entropy(logits, y_true)`:
1. اطرح القيمة العظمى لكل صف (`shifted = logits - np.max(logits, axis=1, keepdims=True)`) لمنع فيضان `np.exp`.
2. احسب مصفوفة احتمالات `Softmax` وتأكد أن مجموع كل صف يساوي `1.0`.
3. احسب متوسط خسارة الإنتروبيا المتقاطعة متعددة الفئات (`Cross-Entropy`) للعينات الحقيقية `y_true` وأرجع `(probs, loss)` مع ضمان استقرار الحساب حتى عند درجات خطية بقيمة `1000.0`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (8 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/linear_and_logistic_gd.py --out /tmp/sdc_t02_s04.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_regression_classification_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم الفرق الرياضي والعملي بين `Ridge` و`Lasso` و`ElasticNet` وأثر `StandardScaler` داخل `Pipeline`.
- [ ] التحقق من صحة التدرجات المنتظمة بالفروق المنتهية وتفسير رسم `Residuals vs Fitted`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_regression_classification_checkpoint.py`](tests/test_regression_classification_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
