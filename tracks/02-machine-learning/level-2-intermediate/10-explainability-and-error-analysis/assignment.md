# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | قابلية التفسير وتحليل الأخطاء

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تدريب `LGBMClassifier` حقيقي على بيانات تضم ميزتين مترابطتين بقوة ($r > 0.92$) وشريحة ضعيفة الأداء، والتحقق من جمعية `TreeSHAP` الدقيقة وتطابقها مع `pred_contrib=True`، وإثبات فخ تخفيف أهمية التبديل، وكشف تباين `ICE` تحت متوسط `PDP`، وتحديد الشريحة الأضعف عبر تحليل شرائح الخطأ، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_explainability_checkpoint.py`](tests/test_explainability_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **دقة جمعية `TreeSHAP` وتطابق `pred_contrib`** | `max_additivity_error < 1e-5` و`max_pred_contrib_diff < 1e-5` | تطابق $\phi_0 + \sum_i \phi_i(x) = f(x)$ على كل عينة اختبار ووضع `pure_noise_feature` في الذيل |
| **كشف فخ تخفيف الارتباط الخطي** | `r > 0.92` + `Grouped Drop > 1.3x Single Sum` | إثبات انخداع التبديل الفردي بالميزات التوأم وكشف الأثر الحقيقي عبر التبديل الجماعي |
| **عدم تجانس منحنيات `ICE` مقابل `PDP`** | `ICE +slope > 20%` و`-slope > 30%` و`std > 0.15` | إثبات وجود ميول فردية متعاكسة يخفيها منحنى `PDP` المتوسط |
| **محلل شرائح الخطأ (`Subgroup Slicing`)** | تحديد `new_thin_file` كأسوأ شريحة بفجوة `FNR > 10%` | تفكيك الأداء عبر الفئات والربيعات (`7` شرائح مهيكلة عبر `Pydantic v2`) |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | توليد لوحة `2x2` التشخيصية دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص `TreeSHAP` وفخ التخفيف بالارتباط (10 دقائق)
افحص [`examples/explainability_error_analysis.py`](examples/explainability_error_analysis.py) وتأكد من فهمك العملي لما يلي:
1. لماذا انخفضت أهمية التبديل الفردية لكل من `credit_utilization_ratio` و`revolving_balance_ratio` بينما قفزت عند تبديلهما معاً كمجموعة واحدة؟
2. لماذا قد يعطي `PDP` انطباعاً بأثر ضعيف لميزة `account_tenure_months` رغم أن لها تأثيراً حاداً ومتضاداً على فئتين مختلفتين من العملاء في `ICE`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `find_worst_error_slice(y_true, y_prob, slice_labels, threshold=0.5)`:
1. لكل شريحة فريدة في `slice_labels`، احسب عدد الصفوف `count` ومعدل الأخطاء السالبة الكاذبة `fn_rate` ودرجة `brier_score`.
2. أرجع قاموس الشريحة الأعلى في `fn_rate` مع حقول `slice_name` و`count` و`fn_rate` و`brier_score`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/explainability_error_analysis.py --out /tmp/sdc_t02_s10.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_explainability_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تشغيل `shap.TreeExplainer` والتحقق من خاصية الجمعية وفهم حدود `SHAP` أمام الاستدلال السببي.
- [ ] التمييز العملي بين `permutation_importance` الفردية والجماعية، وقراءة `PDP + ICE` وتقارير `Subgroup Error Slicing`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_explainability_checkpoint.py`](tests/test_explainability_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المتوسط — مقارنة معيارية لثلاثة نماذج مع الضبط**](../project-benchmark-3-models-tuning/README.md).

[العودة إلى صفحة المحطة](README.md)
