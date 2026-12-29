# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | نماذج الأشجار والتعزيز (`Boosting`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الرياضي والبرمجي من نواة التعزيز التدرجي من الدرجة الثانية (`ExactNewtonGBDT`) ومقارنة التجميع (`RandomForest`) أمام التعزيز (`HistGradientBoosting` و`LightGBM` مع `early_stopping`) على بيانات جدولية غير خطية (`1,500` صف)، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_tree_ensembles_checkpoint.py`](tests/test_tree_ensembles_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صيغتا نيوتن الدقيقتان (`w*` و`Gain`)** | دقة عددية `< 1e-12` + رفض `reg_lambda <= 0` و`gamma < 0` | مطابقة $g_i = p_i - y_i$ و$h_i = p_i(1-p_i)$ و$w_j^* = -\frac{G_j}{H_j+\lambda}$ ومكسب الانقسام $\mathcal{G}_{\text{split}}$ |
| **تقارب `ExactNewtonGBDT` الرتيب** | `Root Gain > 5.0` وهبوط رتيب لخسارة التدريب والتحقق | إثبات انخفاض `LogLoss` في كل خطوة نيوتن وتحسّن التعميم على التحقق |
| **تفوق المجمّعات على الشجرة المفردة** | خفض `LogLoss > 0.15` ورفع `ROC-AUC > +0.05` على الاختبار | إثبات تفوق `ExactNewtonGBDT` و`RandomForest` و`HistGB` و`LightGBM` على الشجرة العميقة |
| **استقرار `Bagging` وحماية `early_stopping`** | `best_iteration_ < 230` و`LogLoss` أفضل من النسخة غير الموقفة | إثبات استقرار تباين `RandomForest` وإيقاف `LightGBM` قبل تضخّم ذيل فرط التخصيص |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/tree_ensembles_boosting.py --out <tmp_path>` دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل نواة نيوتن ومنحنيات التعلّم (10 دقائق)
افحص [`examples/tree_ensembles_boosting.py`](examples/tree_ensembles_boosting.py) وأجب عملياً عما يلي:
1. كيف يحمي المقام $(H_j + \lambda)$ في صيغة $w_j^*$ الأوراق ذات الهيسيان الصغير (عندما تقترب الاحتمالات من `0` أو `1`) من القفزات المتطرفة؟
2. لماذا انخفضت خسارة التحقق في `RandomForest` واستقرّت مع زيادة الأشجار من `10` إلى `200`، بينما ارتفعت خسارة التحقق في `LightGBM` غير الموقف بعد الجولة `29`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_best_1d_newton_split(feature_col, g, h, reg_lambda, gamma)`:
1. رتّب القيم والتدرجات والهيسيان تصاعدياً حسب `feature_col`.
2. احسب المجاميع التراكمية اليسرى واليمنى ($G_L, H_L, G_R, H_R$) ثم مكسب الانقسام المنظّم $\mathcal{G}_{\text{split}}$ لكل نقطة قطع مميزة.
3. أرجع قاموساً يحتوي `threshold` و`gain` و`w_left` و`w_right` وتحقّق من تطابقه مع النواة المرجعية.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/tree_ensembles_boosting.py --out /tmp/sdc_t02_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_tree_ensembles_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب دور التدرج الأول $g_i$ والهيسيان الثاني $h_i$ ومعاملَي التنظيم $\lambda$ و$\gamma$ في تعزيز الأشجار.
- [ ] التمييز العملي بين منحنى استقرار التباين في `Random Forest` ومنحنى فرط التخصيص المحمي بخاصية `early_stopping` في `LightGBM`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_tree_ensembles_checkpoint.py`](tests/test_tree_ensembles_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 06b — تعلم الآلة الجدولي الحديث**](../06b-modern-tabular-ml-gbdt-and-foundation-models/README.md).

[العودة إلى صفحة المحطة](README.md)
