# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | كشف الشذوذ

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء خط كشف شذوذ منعدم التسرب عبر تقسيم حداثة صارم (`Normal Train / Val / Locked Test`) ومقارنة `IsolationForest` و`LOF(novelty=True)` و`EllipticEnvelope` و`Contextual Residual LightGBM` والهجيني بمقاييس `PR-AUC` و`Precision@25` وميزانية إنذار كاذب `FPR <= 2%`، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_anomaly_detection_checkpoint.py`](tests/test_anomaly_detection_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **عزل تقسيم الحداثة والتحقق من الإعدادات** | `zero_leakage == True` + `train_anomaly_count == 0` + `total_rows == 2200` | انعدام تقاطع `train / val / test` وخلو خط الأساس التدريبي من أي شاذ |
| **تفوّق الكاشف السياقي على `IsolationForest`** | `ctx.contextual_recall >= 0.90` + تفوّق `> 0.60` على `IsolationForest` | إثبات عجز `IsolationForest` أمام الشذوذ السياقي وتفوّق نموذج البواقي السياقية |
| **هيمنة الدمج الهجيني (`Hybrid LOF + Contextual`)** | `PR-AUC >= 0.95` + `Precision@25 >= 0.92` + `Global & Ctx Recall >= 0.90` | التقاط كلا نمطي الشذوذ بدقة عالية دون انحياز لطرف واحد |
| **انضباط ميزانية الإنذارات الكاذبة (`FPR Budget`)** | `val_fpr <= 0.02` لجميع الكاشفات و`test_fpr <= 0.04` | معايرة $\tau^*$ على `val` وحدها دون تسرّب من شريحة الاختبار |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم المقارنات الثلاث دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تحليل فشل الكاشفات العامة أمام الشذوذ السياقي (10 دقائق)
افحص [`examples/anomaly_detectors.py`](examples/anomaly_detectors.py) وأجب عملياً عما يلي:
1. لماذا انخفض التقاط `IsolationForest` للشذوذ السياقي إلى `~5.6%` بينما التقط `Contextual Residual (LGBM)` نسبة `100%`؟
2. لماذا استُخدم `5-Fold OOF` لحساب `MAD` البواقي بدلاً من حساب البواقي مباشرةً على تنبؤات التدريب؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `calibrate_fpr_alert_threshold(val_scores, val_y, fpr_budget=0.02)`:
1. استخرج درجات العينات الطبيعية فقط (`val_y == 0`) من شريحة `val`.
2. احسب مستوى الكمّي المصحّح للعينة المحدودة `min(1.0, ceil((n_norm + 1) * (1 - fpr_budget)) / n_norm)`.
3. أرجع العتبة `tau_star` ومعدل الإنذار الكاذب الفعلي على `val`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/anomaly_detectors.py --out /tmp/sdc_t02_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_anomaly_detection_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز العملي بين كشف الحداثة (`Novelty Detection`) وتسرّب التقييم الذاتي (`Self-Eval`).
- [ ] شرح معادلة غابة العزل $s(x, n) = 2^{-E(h(x))/c(n)}$ ولماذا يحتاج الشذوذ السياقي إلى نموذج بواقي سياقية.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_anomaly_detection_checkpoint.py`](tests/test_anomaly_detection_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 14 — الاستدلال السببي والتعلّم الآلي السببي**](../14-causal-inference-overview/README.md).

[العودة إلى صفحة المحطة](README.md)
