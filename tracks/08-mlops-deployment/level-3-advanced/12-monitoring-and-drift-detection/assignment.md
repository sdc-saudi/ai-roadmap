# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | المراقبة وكشف انحراف البيانات والنماذج (`Monitoring & Drift Detection`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من محرك مراقبة انحراف متعدد الإشارات يجمع بين `PSI` و`scipy.stats.ks_2samp` و`jensenshannon` و`wasserstein_distance` و`chi2_contingency` وإزاحة مركز التضمينات، مع فصل صريح بين ضوضاء المدخلات غير الضارة وانحراف المفاهيم تحت تأخر التسميات الفعلية وتصدير مقاييس `Prometheus` عبر `CollectorRegistry` معزول.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_drift_monitoring_checkpoint.py`](tests/test_drift_monitoring_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مقاييس التوزيعات العددية الآمنة مع التكرار** | `PSI == 0.0` و`KS == (0.0, 1.0)` للتوزيعات المتطابقة أو الثابتة | التحقق من `compute_psi` و`compute_ks_test` و`compute_js_and_wasserstein` |
| **مراقبة السمات الفئوية والتضمينات** | كشف الفئات الجديدة (`Unseen Categories`) وإزاحة مركز التضمينات `> 0.90` للمتجهات المتعامدة | التحقق من `compute_categorical_chi2` و`compute_embedding_centroid_shift` |
| **كبح ضوضاء المدخلات غير السببية** | تصنيف `ui_banner_jitter` ضمن `HARMLESS_COVARIATE_NOISE` وشدة `HEALTHY` | التأكد من `recommended_action == "LOG_NOISE_SUPPRESS_RETRAIN"` رغم ارتفاع `PSI >= 0.25` |
| **كشف انحراف المفاهيم تحت تأخر التسميات الفعلية** | تأكيد `CONCEPT_DRIFT_CONFIRMED` عند هبوط `F1` (`> 0.20`) حتى مع ثبات المدخلات | التحقق من فصل `PROXY_DRIFT_PENDING_LABELS` عن `CONCEPT_DRIFT_CONFIRMED` |
| **حراسة العينة الصغيرة وتكرار النوافذ** | إرجاع `INSUFFICIENT_DATA` لأقل من `50` عينة وكبح النبضة الحرجة المفردة | التحقق من `MultiSignalDriftMonitor.evaluate` و`sustained_drift_gate` |
| **تصدير `Prometheus` المعزول** | وجود جميع المقاييس الثمانية (`ml_feature_psi` إلى `ml_concept_drift_f1_drop`) | قراءة مخرجات `DriftPrometheusExporter.scrape_text()` من `CollectorRegistry` معزول |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة المقاييس الإحصائية ومعالجة القيم المتكررة (10 دقائق)
تصفح دوال `_bin_proportions()` و`compute_psi()` و`compute_ks_test()` و`compute_categorical_chi2()` في [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) وافحص كيف تمنع الحماية ضد التكرار انهيار فئات التوزيع (`Bins`).

### المهمة 2 — مقارنة السيناريوهات الأربعة وفحص مخرجات `Prometheus` (10 دقائق)
شغّل [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) وقارن بين تشخيص `HARMLESS_COVARIATE_NOISE` وتشخيص `CONCEPT_DRIFT_CONFIRMED`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`sliding_window_drift_triage_challenge`):
1. شغّل `MultiSignalDriftMonitor.evaluate()` على سلسلة من `3` نوافذ إنتاجية متتابعة (نافذة سليمة، ثم نافذتان متعاقبتان من انحراف التنبؤات أو انحراف المفاهيم).
2. مرّر قائمة شدة النوافذ إلى `sustained_drift_gate(..., required_consecutive=2)` وأرجع قاموساً يضم قرار الاستدعاء (`PAGE_ONCALL` مقابل `SUPPRESS_NOISE`) وأعلى `PSI` مُسجّل وقراءة مقياس `ml_prediction_psi` من `scrape_text()`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/drift_monitoring_engine.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_drift_monitoring_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 13

- [ ] التمييز بدقة بين انحراف مدخلات غير ضار (`Harmless Covariate Noise`) وانحراف المفاهيم المؤكد بالتسميات الفعلية المتأخرة (`Concept Drift`).
- [ ] التحقق من استخدام `CollectorRegistry` معزول وحارس الحد الأدنى للعينة (`50` صفاً) وكبح النبضة المفردة.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_drift_monitoring_checkpoint.py`](tests/test_drift_monitoring_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
