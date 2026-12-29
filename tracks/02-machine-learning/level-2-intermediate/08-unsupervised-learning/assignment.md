# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التعلّم غير الخاضع للإشراف

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات أثر `StandardScaler` كمياً قبل `K-Means++` و`PCA`، والتحقق من تطابق `PCA` مع تفكيك `SVD` ($U_k \Sigma_k V_k^\top$)، ومقارنة `K-Means++` ضد `GaussianMixture` (`BIC/AIC`) على العناقيد الإهليلجية، وتطبيق `HDBSCAN` و`DBSCAN` على الأشكال غير المحدّبة الملوّثة بالشواذ، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_unsupervised_checkpoint.py`](tests/test_unsupervised_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **أثر توحيد القياس (`StandardScaler`)** | `Unscaled PC1 > 99%` + `Scaled ARI > 0.85` بفارق `> 0.50` | إثبات هيمنة الدخل بالريال دون تقييس وإنقاذ التجميع بعد `StandardScaler` |
| **تطابق `PCA` مع تفكيك `SVD`** | أقصى فرق في `Reconstruction MSE < 1e-10` | مطابقة `PCA.inverse_transform` مع $U_k \Sigma_k V_k^\top$ عبر جميع الرتب $k$ |
| **تفوّق `GaussianMixture` على `K-Means++`** | `GMM ARI > 0.90` + فارق `> 0.15` + اختيار `BIC K = 3` | تفوّق التغاير الكامل والاحتمالات الناعمة على الكروي في العناقيد الإهليلجية |
| **`HDBSCAN` و`DBSCAN` على غير المحدّب والشواذ** | `Core ARI > 0.90` + `n_clusters == 2` + `outlier recall >= 85%` | اكتشاف الهلالين دون تحديد $K$ وعزل القيم الشاذة بوسم `-1` |
| **التقييم الداخلي واستقرار البذور + `--out`** | `Best K = 3` (`Silhouette` و`DB`) + `Seed ARI > 0.95` + PNG صالح | ثبات الحل عبر `5` بذور وتصدير رسم تشخيصي نظيف دون ترك ملفات متروكة |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص أثر المقياس ومقارنة العائلات الخوارزمية (10 دقائق)
افحص [`examples/kmeans_pca_clustering.py`](examples/kmeans_pca_clustering.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يلتقط `PC1` أكثر من `99%` من التباين عند تشغيل `PCA` على البيانات الخام دون `StandardScaler`؟
2. كيف يتفوّق `GaussianMixture` على `K-Means++` في العناقيد الإهليلجية، ومتى يصبح `HDBSCAN` الخيار الصحيح بدلاً من كليهما؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `evaluate_cluster_seed_stability(X_scaled, k, seeds)`:
1. شغّل `KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=s)` لكل بذرة في `seeds`.
2. احسب متوسط وأدنى قيمة لمقياس `adjusted_rand_score` بين كل زوجين مختلفين من البذور.
3. أرجع قاموساً يحوي `mean_ari` و`min_ari` و`n_pairs`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/kmeans_pca_clustering.py --out /tmp/sdc_t02_s08.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_unsupervised_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تفسير سبب وجوب `StandardScaler` قبل `K-Means++` و`PCA` وقراءة منحنى `Scree` و`Reconstruction MSE`.
- [ ] التمييز العملي بين `K-Means++` و`GaussianMixture (BIC)` و`HDBSCAN/DBSCAN` ومقاييس `Silhouette` و`Davies-Bouldin` و`ARI`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_unsupervised_checkpoint.py`](tests/test_unsupervised_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 09 — البيانات غير المتوازنة ومعايرة الاحتمالات**](../09-imbalanced-data-and-calibration/README.md).

[العودة إلى صفحة المحطة](README.md)
