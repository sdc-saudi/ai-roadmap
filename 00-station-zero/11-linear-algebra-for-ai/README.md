[الوحدة السابقة: تصوير البيانات](../10-data-visualization/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: التفاضل والتدرجات والتحسين](../12-calculus-and-optimization/README.md)

# الجبر الخطي للذكاء الاصطناعي (المتجهات، التشابه الجيبي، المصفوفات، و`SVD/PCA`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/11-linear-algebra-for-ai/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | الأساس الرياضي للذكاء الاصطناعي (`Mathematical Foundations for AI`) — دفتر Colab تفاعلي (`Colab Notebook` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` الفهم الهندسي للمعايير والتشابه الجيبي والإسقاط و`SVD/PCA` + `45 د` تنفيذ التجارب البصرية في الدفتر وفحص الأبعاد والتعميم + `35 د` إكمال تحدي `# TODO` للبحث الدلالي والإسقاط + `35 د` بوابة `--out` و`pytest`) |
| **المتطلبات السابقة** | [الوحدة 08 — NumPy وPandas](../08-numpy-and-pandas/README.md) · [الوحدة 10 — تصوير البيانات](../10-data-visualization/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/linalg_lab.py`](examples/linalg_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_linalg_checkpoint.py`](tests/test_linalg_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كل نظام ذكاء اصطناعي حديث — من محركات البحث الدلالي (`Semantic Search`) وخطوط الاسترجاع المعزز للتوليد (`RAG`) إلى طبقات الانتباه (`Self-Attention`) وتقليل الأبعاد وضغط أوزان النماذج (`LoRA`) — يُترجم في الذاكرة إلى **متجهات ومصفوفات وموتّرات (`Tensors`)**. حين ينهار نظام استرجاع بسبب متجه صفري يُنتج `NaN`، أو حين تنخدع خوارزمية `PCA` ببيانات غير مُوسَّطة حول الصفر (`Uncentered Data`)، أو تتعطل طبقة خطية بسبب تعارض أبعاد `(B, d_in) @ (d_in, d_out)`، فإن الفهم السطحي لحفظ الصيغ لا يكفي؛ تحتاج إلى حدس هندسي دقيق لعمليات الجبر الخطي وسلوكها الرقمي في `NumPy`.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- حساب معايير المتجهات $L_1$ و$L_2$ و$L_\infty$ وفهم دورها في التنظيم (`Regularization`) وتطبيع التمثيلات الدلالية (`Embeddings`).
- تنفيذ **مصفوفة التشابه الجيبي (`Cosine Similarity Matrix`)** بالكامل عبر ضرب المصفوفات والتعميم (`Broadcasting`) في `NumPy` مع حماية صريحة من المتجهات الصفرية (`Zero-Norm Guard`)، وربطها مباشرة باسترجاع أعلى $k$ مستندات (`Top-k Semantic Search`).
- حساب **الإسقاط المتعامد (`Orthogonal Projection`)** والتحقق من تعامد الباقي (`Residual`) ونظرية فيثاغورس داخل الفضاء المتجهي.
- تفكيك أي مصفوفة عبر **تحليل القيم المفردة (`SVD`)** لإعادة البناء منخفض الرتبة (`Low-Rank Reconstruction`) وبناء **تحليل المكونات الرئيسية (`PCA`)** بطريقة مستقرة رقمياً وموسَّطة حول المتوسط الحسابي.
- اجتياز جميع اختبارات [`tests/test_linalg_checkpoint.py`](tests/test_linalg_checkpoint.py) بنسبة `100%` مع توليد مخططات `Matplotlib` صامتة عبر `--out`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر أداة الجبر الخطي والمقياس الهندسي المناسبين لحجم المصفوفات وطبيعة المهمة:

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مقياس تشابه التمثيلات النصية (`RAG` والبحث الدلالي)** | **التشابه الجيبي (`Cosine Similarity`)** على متجهات مطبَّعة طولياً ($\|\mathbf{x}\|_2 = 1$) عبر الضرب النقطي `@` | استخدم المسافة الإقليدية (`L2`) عندما يحمل **طول المتجه** نفسه دلالة فيزيائية أو إحصائية مقصودة | مقارنة نصوص بأطوال مختلفة باستخدام ضرب نقطي غير مطبَّع يسمح للمتجهات الطويلة بهيمنة الترتيب |
| **حل الأنظمة الخطية وحساب `PCA`** | **`np.linalg.svd` / `np.linalg.solve`** بدلاً من تشكيل مصفوفة التغاير $\mathbf{X}^\top \mathbf{X}$ صراحةً | استخدم `Randomized SVD` (مثل `sklearn.utils.extmath.randomized_svd`) عند مصفوفات ضخمة تتجاوز عشرات الآلاف من الأعمدة | حساب المصفوفة المعكوسة `np.linalg.inv(A) @ b` أو تشغيل `PCA` قبل طرح المتوسط الحسابي $\boldsymbol{\mu}$ |
| **ضرب المصفوفات المجمّع (`Batched MatMul`)** | **مشغّل `@` و`np.einsum`** مع فحص صريح للأبعاد (`assert X.shape[-1] == W.shape[0]`) | انتقل إلى `PyTorch` على وحدة GPU (`BF16`/`FP16` Tensor Cores) عند تدريب الشبكات العصبية العميقة | الحلقات المتداخلة `for` بلغة Python لحساب التشابه الزوجي أو ضرب المصفوفات |
| **ضغط الأوزان وتمثيل البيانات منخفض الرتبة** | **التقريب منخفض الرتبة عبر `SVD` (`Truncated SVD`)** ومبدأ `LoRA` ($\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$) | أبقِ المصفوفة كاملة الرتبة عندما يكون طيف القيم المفردة مسطّحاً ولا توجد فجوة طاقة واضحة | اختيار رتبة $k$ عشوائياً دون فحص منحنى الطاقة التراكمية (`Cumulative Explained Energy`) |

> **متى لا تستخدم `PCA` أو الإسقاط الخطي أصلاً؟**
> يفترض تحليل `PCA` أن البنية الجوهرية للبيانات خطية وأن الاتجاهات ذات التباين الأعلى هي الأكثر فائدة للتنبؤ. إذا كانت الفئات متداخلة على سطوح غير خطية معقدة، أو كانت الميزة الأكثر تمييزاً للهدف ذات تباين عددي صغير، فقد يدمّر `PCA` الإشارة المهمة؛ حينها يفضّل التمثيل غير الخطي أو اختيار الميزات الموجَّه بالهدف (`Supervised Feature Selection`).

---

## الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["بيانات وتمثيلات نصية (N x d)"] --> NORM["معايير L1/L2 وتطبيع المتجهات"]
    NORM --> COS["التشابه الجيبي Q @ D^T (بحث دلالي Top-k)"]
    RAW --> CENTER["توسيط البيانات X_c = X - mu"]
    CENTER --> SVD["تحليل القيم المفردة SVD: U Sigma V^T"]
    SVD --> PCA["محاور PCA وإعادة البناء منخفض الرتبة A_k"]
```

### 1. معايير المتجهات (`Norms`) والضرب النقطي والتشابه الجيبي

لأي متجه $\mathbf{x} = (x_1, \dots, x_d)^\top \in \mathbb{R}^d$، نقيس حجمه عبر عائلة معايير $L_p$:

$$\|\mathbf{x}\|_1 = \sum_{i=1}^{d} |x_i|, \qquad \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{d} x_i^2} = \sqrt{\mathbf{x}^\top \mathbf{x}}, \qquad \|\mathbf{x}\|_\infty = \max_{1 \le i \le d} |x_i|$$

في محركات البحث الدلالي والتمثيلات النصية (`Text Embeddings`)، نربط الضرب النقطي بالزاوية الهندسية $\theta$ بين متجه الاستعلام $\mathbf{q}$ ومتجه المستند $\mathbf{d}$:

$$\cos(\theta) = \frac{\mathbf{q}^\top \mathbf{d}}{\|\mathbf{q}\|_2 \, \|\mathbf{d}\|_2} = \hat{\mathbf{q}}^\top \hat{\mathbf{d}} \in [-1, 1]$$

حيث $\hat{\mathbf{q}} = \mathbf{q} / \|\mathbf{q}\|_2$. تلاحظ فوراً خاصية حاسمة: **التشابه الجيبي لا يتأثر بضرب المتجه في أي ثابت موجب** ($\cos(c\mathbf{q}, \mathbf{d}) = \cos(\mathbf{q}, \mathbf{d})$ لكل $c > 0$)، مما يفصل اتجاه المعنى الدلالي عن طول المتجه. وعند تجميع $m$ استعلاماً في المصفوفة $\hat{\mathbf{Q}} \in \mathbb{R}^{m \times d}$ و$n$ مستنداً في $\hat{\mathbf{D}} \in \mathbb{R}^{n \times d}$، نحصل على مصفوفة التشابه كاملة بعملية ضرب مصفوفات واحدة:

$$\mathbf{S} = \hat{\mathbf{Q}} \hat{\mathbf{D}}^\top \in \mathbb{R}^{m \times n}$$

### 2. الإسقاط المتعامد (`Orthogonal Projection`) وتفكيك `SVD` و`PCA`

لإسقاط متجه $\mathbf{v}$ على اتجاه متجه غير صفري $\mathbf{u}$، نحصل على المركّبة الموازية $\mathbf{p}$ والباقي المتعامد $\mathbf{r}$:

$$\mathbf{p} = \operatorname{proj}_{\mathbf{u}}(\mathbf{v}) = \frac{\mathbf{v}^\top \mathbf{u}}{\|\mathbf{u}\|_2^2} \mathbf{u}, \qquad \mathbf{r} = \mathbf{v} - \mathbf{p}, \qquad \mathbf{r}^\top \mathbf{u} = 0$$

أما لأي مصفوفة مستطيلة $\mathbf{A} \in \mathbb{R}^{m \times n}$، فإن **تحليل القيم المفردة (`Singular Value Decomposition — SVD`)** يفككها إلى تدوير وتحجيم وتدوير:

$$\mathbf{A} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$$

وتُثبت نظرية **إيكارت–يونغ (`Eckart-Young-Mirsky`)** أن أفضل تقريب للمصفوفة $\mathbf{A}$ برتبة $k \le r$ تحت معيار فروبينيوس (`Frobenius Norm`) هو الاحتفاظ بأكبر $k$ قيم مفردة فقط:

$$\mathbf{A}_k = \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^\top, \qquad \text{Explained Energy}(k) = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2}$$

وعند تطبيق `SVD` على مصفوفة البيانات **المُوسَّطة** $\mathbf{X}_c = \mathbf{X} - \mathbf{1}\boldsymbol{\mu}^\top$، تكون صفوف $\mathbf{V}^\top$ هي بالضبط المتجهات الذاتية (`Eigenvectors`) لمصفوفة التغاير $\mathbf{C} = \frac{1}{n-1}\mathbf{X}_c^\top \mathbf{X}_c$، وتكون القيم الذاتية $\lambda_i = \sigma_i^2 / (n - 1)$ دون تربيع رقم الشرط (`Condition Number`)!

---

## أعطال الجبر الخطي الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الهندسي أو الرقمي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. قسمة صامتة على الصفر في التشابه الجيبي** | ظهور `NaN` في نتائج البحث وانهيار ترتيب `Top-k` | استعلام فارغ أو مستند خارج المفردات يمتلك معياراً صفرياً $\|\mathbf{q}\|_2 = 0$ | استخدام قسمة مشروطة (`np.divide(..., where=norms > eps, out=zeros)`) وتقليم الناتج إلى `[-1, 1]` |
| **2. تشغيل `PCA` دون توسيط البيانات** | انحراف المحور الرئيسي الأول `PC1` نحو متجه المتوسط $\boldsymbol{\mu}$ بدلاً من اتجاه التباين | نسيان طرح المتوسط العمودي `X - X.mean(axis=0)` قبل استدعاء `SVD` | توسيط بيانات التدريب بمتوسطها $\boldsymbol{\mu}_{\text{train}}$ وحفظه لتطبيقه على بيانات الاختبار دون تسرب |
| **3. التعميم الصامت الخاطئ (`Silent Broadcasting`)** | نتائج حسابية خاطئة تماماً بلا أي استثناء من Python | جمع مصفوفة `(N, 1)` مع متجه `(N,)` مما ينتج مصفوفة `(N, N)` عن غير قصد | فحص الأبعاد صراحةً (`assert`) واستخدام `keepdims=True` وتسمية الأبعاد بوضوح |
| **4. حساب المعكوس `np.linalg.inv(A) @ b`** | أخطاء تقريب فادحة وبطء مضاعف على المصفوفات سيئة التكييف | تشكيل المعكوس الصريح بدلاً من التحليل المباشر (`LU`/`QR`/`SVD`) | استخدام `np.linalg.solve(A, b)` للأنظمة المربعة و`np.linalg.lstsq(A, b, rcond=None)` للمربعات الصغرى |
| **5. تربيع رقم الشرط عبر $\mathbf{X}^\top \mathbf{X}$** | فقدان دقة القيم الذاتية الصغيرة في `PCA` والانحدار الخطي | تكوين المصفوفة التربيعية $\mathbf{X}^\top \mathbf{X}$ يضاعف الحساسية العددية من $\kappa(\mathbf{X})$ إلى $\kappa(\mathbf{X})^2$ | الاعتماد المباشر على `np.linalg.svd(X_centered, full_matrices=False)` لاستخراج المحاور والتباين |
| **6. تذبذب إشارات محاور `PCA` بين التشغيلات** | انقلاب رسومات الإسقاط وتعارض اختبارات التراجع الآلية | إذا كان $\mathbf{v}_i$ متجهاً ذاتياً فإن $-\mathbf{v}_i$ متجه ذاتي صالح كذلك | توحيد الإشارة حتمياً بجعل العنصر الأكبر بالقيمة المطلقة في كل محور موجباً |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **رسوم `Matplotlib` المدمجة فعلياً داخل الدفتر**: لوحة **الإسقاط المتعامد وخريطة حرارة التشابه الجيبي للتمثيلات الدلالية**، ولوحة **محاور `PCA` المُوسَّطة ومنحنى طاقة تفكيك `SVD` منخفض الرتبة**، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/linalg_lab.py --out /tmp/sdc_linalg.png
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_linalg_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **الحدس الهندسي والمعادلات (35 دقيقة):** المعايير $L_1/L_2/L_\infty$، التشابه الجيبي للتمثيلات، الإسقاط المتعامد، وتفكيك `SVD/PCA`.
2. **التطبيق البصري في الدفتر (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) واستكشاف خريطة التشابه الجيبي، وتجربة تغيير الرتبة $k$ ومراقبة خطأ فروبينيوس.
3. **إكمال تحدي المتعلّم `# TODO` (35 دقيقة):** بناء محرك بحث دلالي مُطبَّع (`l2_normalize_and_search`) وتنفيذ إسقاط متعامد يتحقق من تعامد الباقي رقمياً.
4. **بوابة إثبات البناء و`--out` (35 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_linalg_checkpoint.py`](tests/test_linalg_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Mathematics for Machine Learning (Open-Access Book)](https://mml-book.github.io/) — الكتاب المرجعي المفتوح (الفصول 2–4 و10) حول الجبر الخطي والتحليل الطيفي و`SVD` و`PCA` لتعلّم الآلة.
- [NumPy Linear Algebra Reference (`numpy.linalg`)](https://numpy.org/doc/stable/reference/routines.linalg.html) — التوثيق الرسمي لدوال `svd` و`norm` و`eigh` و`solve` في NumPy.
- [NumPy Broadcasting Official Guide](https://numpy.org/doc/stable/user/basics.broadcasting.html) — القواعد الرسمية الدقيقة لتوافق الأبعاد والتعميم دون حلقات.
- [Dive into Deep Learning — Linear Algebra](https://d2l.ai/chapter_preliminaries/linear-algebra.html) — شرح تطبيقي للمتجهات والمصفوفات والمعايير والضرب المصفوفي بأكواد عملية.
- [Stanford CS229 — Linear Algebra Review (PDF)](https://cs229.stanford.edu/section/cs229-linalg.pdf) — ملخص جامعي مركز للمصفوفات المتماثلة والقيم الذاتية والإسقاطات.
- [3Blue1Brown — Linear Algebra Interactive Lessons](https://www.3blue1brown.com/topics/linear-algebra) — شروحات بصرية تفاعلية للتحويلات الخطية والضرب النقطي والمتجهات الذاتية.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Essence of Linear Algebra (قائمة تشغيل، 16 محاضرة)](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) *(EN — الحدس البصري الأهم للمتجهات والتحويلات الخطية والقيم الذاتية)*.
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN — شرح واضح للتشابه الجيبي وتطبيقه في النصوص والبحث الدلالي)*.
- [StatQuest — Principal Component Analysis (PCA), Step-by-Step](https://www.youtube.com/watch?v=FgakZw6K1QQ) *(EN — تفصيل خطوة بخطوة لآلية عمل `PCA` وتفسير نسبة التباين المفسَّر)*.

[الوحدة السابقة: تصوير البيانات](../10-data-visualization/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: التفاضل والتدرجات والتحسين](../12-calculus-and-optimization/README.md)
