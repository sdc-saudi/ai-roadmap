[المحطة السابقة: ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md)

---

# المحطة 08 — `Unsupervised learning` | التعلّم غير الخاضع للإشراف

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/08-unsupervised-learning/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` هندسة المسافات وتوحيد القياس وتحليل `SVD PCA` ونماذج `GMM` و`HDBSCAN` + `45 د` مختبر التباين بين البيانات غير المقيّسة والمقيّسة ومقارنة `K-Means++` ضد `GMM` و`HDBSCAN/DBSCAN` + `35 د` تحدي المتعلّم `# TODO` لحساب مصفوفة استقرار البذور + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [محطة صفر `11` — الجبر الخطي للذكاء الاصطناعي](../../../../00-station-zero/11-linear-algebra-for-ai/README.md) · [المحطة 07 — ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/kmeans_pca_clustering.py`](examples/kmeans_pca_clustering.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_unsupervised_checkpoint.py`](tests/test_unsupervised_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في معظم مهام تقسيم شرائح العملاء واكتشاف الأنماط التشغيلية وضغط الأبعاد، لا تتوفر تسميات جاهزة (`Unlabeled Data`). وهنا يقع الممارسون في خطأين قاتلين: الأول تشغيل خوارزميات قائمة على المسافة الإقليدية مثل `K-Means` أو `PCA` على ميزات مختلطة المقاييس (الدخل السنوي بالريال `24,000..240,000` بجانب العمر `19..72` ونسبة الادخار `0.01..0.65`) دون توحيد القياس، فتبتلع ميزة الدخل `> 99%` من التباين وتعمي النموذج كلياً! والثاني افتراض أن كل العناقيد كروية متساوية الحجم وخالية من القيم الشاذة، مما يجعل `K-Means` يفشل بوضوح أمام العناقيد الإهليلجية المتداخلة (`Anisotropic`) أو الأشكال غير المحدّبة الملوّثة بالضوضاء (`Non-Convex + Outliers`).

تقدّم هذه المحطة منظومة تعلّم غير خاضع للإشراف متكاملة باستخدام `scikit-learn` الأصيل: إثبات كمّي لأثر `StandardScaler` قبل `K-Means++` و`PCA`، والتحقق الدقيق من تطابق `PCA` مع تفكيك القيم المفردة `SVD` ($X \approx U_k \Sigma_k V_k^\top$) مع منحنى خطأ إعادة البناء (`Reconstruction MSE`)، ومقارنة `K-Means++` ضد **نماذج المزيج الغاوسي (`GaussianMixture`)** بالاحتمالات الناعمة واختيار عدد المكوّنات عبر `BIC/AIC`، ثم تطبيق التجميع القائم على الكثافة **`HDBSCAN`** و**`DBSCAN`** لاكتشاف الأشكال غير المحدّبة وعزل القيم الشاذة (`label == -1`) دون تحديد $K$ مسبقاً، وأخيراً تقييم جودة واستقرار العناقيد عبر `Silhouette` و`Davies-Bouldin` و`ARI` عبر بذور عشوائية متعددة.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- مقارنة كمية بين `K-Means++` و`PCA` قبل وبعد `StandardScaler` على بيانات عملاء مختلطة المقاييس (إثبات سيطرة الدخل بالريال على `> 99%` من تباين `PC1` الخام وقفزة `ARI` بعد التقييس).
- تنفيذ `PCA` عبر `SVD` والتحقق من منحنى التباين المفسَّر التراكمي (`Scree Curve`) وتطابق خطأ إعادة البناء `Reconstruction MSE` مع $U_k \Sigma_k V_k^\top$ بدقة أقل من `1e-10`.
- مقارنة `K-Means++` الكروي ضد **`GaussianMixture(covariance_type="full")`** على عناقيد إهليلجية مائلة مع استخراج احتمالات الانتماء الناعمة واختيار `K` الأمثل عبر **`BIC/AIC`**.
- تشغيل **`sklearn.cluster.HDBSCAN`** و**`DBSCAN`** على بيانات غير محدّبة (`Moons`) ملوّثة بنقاط شاذة لاكتشاف العنقودين تلقائياً ووسم الشواذ بالقيمة `-1`.
- حساب مؤشرات التقييم الداخلية (`Silhouette` و`Davies-Bouldin`) والخارجية/الاستقرار (`Adjusted Rand Index` عبر `5` بذور) واجتياز [`tests/test_unsupervised_checkpoint.py`](tests/test_unsupervised_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تقسيم شرائح سريعة متقاربة الكثافة والكروية** | **`StandardScaler` + `KMeans(init="k-means++", n_init=10)`** | اختر `MiniBatchKMeans` إذا تجاوزت البيانات `500K` صف وزادت سرعة التحديث المطلوبة | تشغيل `K-Means` قبل توحيد القياس أو الاعتماد على `Inertia` وحدها لاختيار `K` |
| **عناقيد إهليلجية متداخلة تحتاج احتمالات انتماء ناعمة** | **`GaussianMixture(covariance_type="full")` + اختيار `K` عبر `BIC`** | استخدم `covariance_type="diag"` عندما ترتفع الأبعاد مقارنةً بعدد الصفوف | فرض حدود قرار حادة (`Hard Assignment`) على عملاء يقعون على الحدود المتداخلة |
| **عناقيد غير محدّبة بكثافات متباينة وقيم شاذة** | **`sklearn.cluster.HDBSCAN` (مدمج أصلاً في `scikit-learn`)** | اختر `DBSCAN` فقط إذا كانت كثافة جميع العناقيد متجانسة ويمكن ضبط `eps` بسهولة | إجبار القيم الشاذة على الانضمام إلى أقرب عنقود عبر `K-Means` مما يفسد المراكز |
| **ضغط الأبعاد الخطي وتشخيص الارتباطات** | **`StandardScaler` + `PCA` عبر `SVD` مع فحص `Reconstruction MSE`** | اختر `UMAP` للعرض البصري الاستكشافي غير الخطي فقط (وليس كبديل رياضي لتفكيك `SVD`) | تفسير المسافات العالمية في إسقاطات `t-SNE/UMAP` كمسافات إقليدية حقيقية |

> **متى لا تستخدم التعلّم غير الخاضع للإشراف؟**
> لا تستخدم التجميع غير الخاضع للإشراف إذا كان لديك هدف أعمال واضح وقابل للتسمية (مثل تسرب العملاء أو الاحتيال)؛ فالتعلّم الخاضع للإشراف يوجّه النموذج مباشرةً نحو الهدف بدلاً من تجميع تباينات عشوائية غير مرتبطة بقيمة الأعمال. كذلك تجنّب تجميع بيانات جدولية عالية الأبعاد (`> 50` عموداً مع أعمدة ضوضاء أو فئات كثيرة) قبل اختيار الخصائص أو ضغطها؛ لأن **لعنة الأبعاد (`Curse of Dimensionality`)** تجعل المسافات الإقليدية تتقارب وتفقد قدرتها التمييزية.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["بيانات مختلطة المقاييس"] --> SC["StandardScaler (توحيد المتوسط والتباين)"]
    SC --> PCA["SVD PCA (ضغط الأبعاد + Reconstruction MSE)"]
    SC --> KM["K-Means++ (عناقيد كروية + Silhouette / DB)"]
    SC --> GMM["GaussianMixture (عناقيد إهليلجية + احتمالات ناعمة + BIC)"]
    SC --> HDB["HDBSCAN / DBSCAN (أشكال غير محدّبة + عزل الشواذ -1)"]
```

### 1. تحليل المكونات الرئيسية وتقريب الرتبة الدنيا (`SVD PCA`)

بعد توحيد القياس وتوسيط المصفوفة $X \in \mathbb{R}^{n \times d}$، يبحث `PCA` عن مصفوفة إسقاط متعامدة $W \in \mathbb{R}^{d \times k}$ ($W^\top W = I_k$) وتمثيل مضغوط $Z = X W$ لتقليل خطأ إعادة البناء بأقل معيار فروبينيوس:

$$\min_{W^\top W = I_k} \left\| X - Z W^\top \right\|_F^2 = \min_{W^\top W = I_k} \left\| X - X W W^\top \right\|_F^2$$

وبحسب نظرية **إيكارت-يونغ (`Eckart-Young`)**، يُعطى الحل الأمثل مباشرةً عبر تفكيك القيم المفردة $X = U \Sigma V^\top$ بأخذ أول $k$ أعمدة: $\hat{X}_k = U_k \Sigma_k V_k^\top$، وتساوي نسبة التباين المفسَّر للرتبة $k$ المقدار $\sum_{j=1}^k \sigma_j^2 / \sum_{j=1}^d \sigma_j^2$.

### 2. لوغاريتم الإمكان ومعيار بايز في المزيج الغاوسي (`GMM Log-Likelihood & BIC`)

ينمذج `GaussianMixture` كثافة البيانات كمزيج مرجّح من $K$ توزيعات غاوسية متعددة المتغيرات $\mathcal{N}(x_i \mid \mu_k, \Sigma_k)$ بأوزان $\pi_k$:

$$\log p(X \mid \Theta) = \sum_{i=1}^{n} \log \left( \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \right), \qquad \text{BIC}(K) = p_K \ln(n) - 2 \log p(X \mid \hat{\Theta}_K)$$

حيث $p_K$ عدد المعاملات الحرة؛ واختيار $K$ المصغّر لمعيار `BIC` يعاقب التعقيد الزائد ويحمي من تقسيم العنقود الواحد إلى مكوّنات وهمية.

### 3. معامل الظل (`Silhouette Coefficient`)

لكل نقطة $i$، ليكن $a(i)$ متوسط المسافة إلى بقية نقاط عنقودها، و$b(i)$ أصغر متوسط مسافة إلى نقاط أي عنقود مجاور آخر؛ عندئذٍ يُحسب معامل الظل كما يلي:

$$s(i) = \frac{b(i) - a(i)}{\max\bigl(a(i),\, b(i)\bigr)} \in [-1, +1]$$

تقترب القيمة من $+1$ عند انفصال العناقيد وتماسكها، بينما تشير القيم القريبة من $0$ أو السالبة إلى تداخل أو تعيين خاطئ.

---

## 3. أعطال التعلّم غير الخاضع للإشراف الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تجاهل توحيد القياس قبل `K-Means` أو `PCA`** | سيطرة ميزة الدخل بالريال على `> 99%` من التباين وإهمال بقية الميزات | اعتماد المسافة الإقليدية والتغاير على وحدات القياس الخام | تطبيق `StandardScaler` (أو `RobustScaler` مع الشواذ) داخل خط أنابيب موحّد |
| **2. استخدام `K-Means` على عناقيد إهليلجية أو غير محدّبة** | تمزيق العناقيد المتطاولة ودمج شرائح متمايزة | افتراض `K-Means` حدود فورونوي كروية متساوية التباين | الانتقال إلى `GaussianMixture(covariance_type="full")` للإهليلجي أو `HDBSCAN` لغير المحدّب |
| **3. إجبار القيم الشاذة على الانضمام للعناقيد** | انحراف المراكز وتضليل تقارير شرائح الأعمال | غياب فئة ضوضاء صريحة في `K-Means` | اعتماد `HDBSCAN` أو `DBSCAN` لعزل الشواذ صراحةً بوسم `-1` قبل التلخيص |
| **4. اختيار `K` بأقل `Inertia` فقط دون اختبار الاستقرار** | شرائح هشة تتغير كلما أُعيد التدريب ببذرة جديدة | تناقص `Inertia` الرتيب دائماً مع زيادة `K` | الجمع بين `Silhouette` و`Davies-Bouldin` و`BIC` واختبار استقرار `ARI` عبر بذور متعددة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تقارن منحنى `PCA Scree` وخطأ إعادة البناء، وفشل `K-Means` مقابل نجاح `GMM` على العناقيد الإهليلجية، وتفوق `HDBSCAN` على الأشكال غير المحدّبة الملوّثة بالشواذ، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/kmeans_pca_clustering.py --out /tmp/sdc_t02_s08.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_unsupervised_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Clustering User Guide](https://scikit-learn.org/stable/modules/clustering.html) — الدليل الرسمي الشامل لخوارزميات التجميع ومؤشرات التقييم (`Silhouette` و`Davies-Bouldin` و`ARI`).
- [scikit-learn — Gaussian Mixture Models](https://scikit-learn.org/stable/modules/mixture.html) — شرح نماذج المزيج الغاوسي والاحتمالات الناعمة واختيار عدد المكوّنات عبر `BIC` و`AIC`.
- [scikit-learn — HDBSCAN Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html) — التوثيق الرسمي للتجميع الكثافي الهرمي المدمج في `scikit-learn` وعزل الضوضاء (`-1`).
- [scikit-learn — Principal Component Analysis (PCA)](https://scikit-learn.org/stable/modules/decomposition.html#pca) — تفاصيل تفكيك `SVD` ونسبة التباين المفسَّر وإعادة البناء.
- [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) — الفصل المرجعي للتعلّم غير الخاضع للإشراف والتجميع وخفض الأبعاد.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — K-means Clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) *(EN — شرح بصري واضح لخوارزمية K-means وتحديث المراكز)*.
- [StatQuest — Principal Component Analysis (PCA)](https://www.youtube.com/watch?v=FgakZw6K1QQ) *(EN — تفصيل خطوة بخطوة لتحليل المكونات الرئيسية ونسبة التباين المفسَّر)*.

---

[المحطة السابقة: ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: البيانات غير المتوازنة ومعايرة الاحتمالات](../09-imbalanced-data-and-calibration/README.md)
