[المحطة السابقة: نماذج الأشجار والتعزيز](../06-tree-ensembles-and-boosting/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md)

---

# المحطة 06b — `Modern tabular ML: GBDTs & foundation models` | تعلّم الآلة الجدولي الحديث (`GBDT` والنماذج التأسيسية)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-2-intermediate/06b-modern-tabular-ml-gbdt-and-foundation-models/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع خلية اختيارية مقفلة لنموذج `TabPFN v2` على `GPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` الفرز الأمثل لفيشر للفئات والتوجيه الأصيل للقيم المفقودة `MNAR` والقيود الرتيبة + `45 د` النماذج التأسيسية الجدولية `TabPFN v2 / TabICL` وسياسة قرار الإنتاج `Pydantic v2` + `40 د` تحدي المتعلّم `# TODO` للتحقق من انتهاكات الرتابة + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 06 — نماذج الأشجار والتعزيز (`Boosting`)](../06-tree-ensembles-and-boosting/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/modern_tabular_playbook.py`](examples/modern_tabular_playbook.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_modern_tabular_checkpoint.py`](tests/test_modern_tabular_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لم تعد هندسة النماذج الجدولية في عام `2026` تقتصر على ترميز `One-Hot` عشوائي وإسقاط القيم المفقودة بالتعويض المتوسط ثم تشغيل نموذج تعزيز تقليدي. في أنظمة المخاطر الائتمانية والاحتيال والتجارة الإلكترونية، يؤدي تطبيق `OneHotEncoder` على خصائص فئوية عالية التعدد (`80–100+` فئة) إلى انفجار الأبعاد وبطء التدريب وتجزئة الأشجار، كما يؤدي التعويض المتوسط (`Mean/Median Imputation`) لقيم مفقودة غير عشوائية (`MNAR`) إلى دمج العملاء عاليي المخاطر داخل الشريحة الآمنة وتدمير إشارة الفقدان. وفوق ذلك ترفض الجهات الرقابية نماذج المخاطر التي تنخفض فيها احتمالية التعثر عندما ترتفع نسبة الدين إلى الدخل (`Non-Monotonic Inversion`).

بالتوازي مع نضج محركات التعزيز بالهستوغرام (`LightGBM` و`CatBoost` و`XGBoost` و`HistGradientBoosting`)، ظهرت **النماذج التأسيسية الجدولية (`Tabular Foundation Models`)** مثل **`TabPFN v2`** و**`TabICL`**، التي تقرّب التوزيع الخلفي البايزي عبر **التعلّم داخل السياق (`In-Context Learning`)** دون أي تحديث تدرجي لكل مجموعة بيانات! تمنحك هذه المحطة دليل القرار الإنتاجي الكامل لاختيار المحرك الصحيح وفق حجم البيانات، زمن الاستجابة، والقيود الرقابية.

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- مقارنة كمية بين **الانقسام الفئوي الأصيل بفرز فيشر (`Fisher Optimal Categorical Sorting`)** في `LightGBM` (`5` أعمدة، أسرع بأكثر من `3x` و`PR-AUC = 0.8028`) مقابل `OneHotEncoder` (`113` عموداً، `PR-AUC = 0.7642`).
- إثبات تفوق **التوجيه الأصيل للقيم المفقودة (`Native NaN Routing`)** في `LightGBM` و`HistGradientBoosting` (`PR-AUC > 0.82`) على التعويض المتوسط المدمّر (`PR-AUC = 0.7740`) تحت فقدان `MNAR` ائتماني.
- إثبات تحقيق **صفر انتهاكات رتابة (`0 / 1,200`)** رياضياً باستخدام `monotone_constraints` في `LGBMClassifier` مقابل `406` انقلابات غير رتيبة في الشجرة غير المقيدة.
- تنفيذ منحنى كفاءة العينات (`N in [120, 300, 800, 2000]`) وتطبيق سياسة قرار `Pydantic v2` حازمة لحدود `TabPFN v2 / TabICL` مع خلية Colab اختيارية مقفلة (`RUN_TABPFN_LIVE = False`) واجتياز [`tests/test_modern_tabular_checkpoint.py`](tests/test_modern_tabular_checkpoint.py) بنسبة `100%`.

### مقارنة محركات البيانات الجدولية الإنتاجية (2026)

| المحرك | آلية الفئات وقيم `NaN` | القيود الرتيبة | أفضل نطاق حجم (`N`) | زمن الاستدلال (`CPU`) | متى تختاره افتراضياً؟ |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`LightGBM`** | فرز فيشر الأصيل (`pandas.Categorical`) + مسار `NaN` أصيل | مدعومة (`monotone_constraints`) | `1,000` – `10M+` صف | فائق السرعة (`< 1–3 ms`) | الافتراضي الأول للإنتاج واسع النطاق والكمون الصارم والقيود الرقابية |
| **`CatBoost`** | ترميز إحصائي مرتّب (`Ordered Target Statistics`) وتفاعلات فئوية + `NaN` أصيل | مدعومة (`monotone_constraints`) | `1,000` – `5M` صف | سريع جداً (أشجار متماثلة) | عندما تهيمن الأعمدة الفئوية عالية التعدد وتريد معايرة قوية بأقل ضبط |
| **`XGBoost` (`hist`)** | تقسيم هستوغرامي + فئات أصيلة (`enable_categorical`) + `NaN` أصيل | مدعومة (`monotone_constraints`) | `1,000` – `10M+` صف | فائق السرعة (`C++/GPU`) | عند الحاجة لتكامل `GPU` ناضج أو توزيع عبر `Spark / Dask` |
| **`HistGradientBoosting`** | فئات أصيلة (`categorical_features`) + `NaN` أصيل مدمج في `scikit-learn` | مدعومة (`monotonic_cst`) | `1,000` – `500K` صف | سريع (`CPU`) | عندما تريد حزمة `scikit-learn` نقية دون اعتماديات خارجية |
| **`TabPFN v2` / `TabICL`** | تعلّم داخل السياق عبر محوّل مدرّب على توزيعات سببية تركيبية (`SCM Priors`) | غير مضمونة صارماً | `50` – `10,000` (`TabPFN v2`) / حتى `50,000` (`TabICL`) | بطيء على `CPU` (يحتاج `GPU`) | البيانات الصغيرة والمتوسطة السريعة النمذجة دون قيود رتابة أو `SLA < 5ms` |

> **متى لا تستخدم `TabPFN v2`؟**
> لا تستخدم `TabPFN v2` في الإنتاج عند تحقق أيٍّ من الحدود الصلبة التالية: (1) تجاوز حجم التدريب `50,000` صف أو `500` خاصية حيث تتصاعد كلفة الانتباه التربيعية وتضيق نافذة السياق؛ (2) وجود اتفاقية زمن استجابة صارمة أقل من `5 ms` على `CPU`؛ (3) الحاجة إلى **قيود رتابة رقابية صارمة (`0` انتهاكات)** في الائتمان والتأمين؛ أو (4) وجود **انزياح توزيعي أو استقراء خارج النطاق (`Domain-Shift Extrapolation`)** يتجاوز التوزيعات التركيبية التي دُرّبت عليها الشبكة مسبقاً. في كل هذه الحالات التزم بمحرك `LightGBM` أو `CatBoost`.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart TD
    REQ["طلب اختيار المحرك الجدولي (Pydantic Policy)"] --> CHK{"هل N <= 50k و D <= 500 وبدون قيود رتابة أو SLA < 5ms على CPU؟"}
    CHK -- "لا (بيانات ضخمة أو كمون صارم أو رتابة)" --> GBDT["LightGBM / CatBoost / XGBoost"]
    GBDT --> CAT["فرز فيشر للفئات: G_k / (H_k + lambda)"]
    GBDT --> NAN["توجيه NaN الأصيل لأعلى مكسب انقسام"]
    GBDT --> MONO["قيود رتابة صارمة: 0 انتهاكات"]
    CHK -- "نعم (بيانات صغيرة إلى متوسطة مع GPU)" --> PFN["TabPFN v2 / TabICL (تعلّم داخل السياق)"]
    PFN --> POST["تقريب التوزيع الخلفي البايزي p(y | x, D_train)"]
```

### 1. فرز فيشر الأمثل للخصائص الفئوية (`Fisher Optimal Categorical Sorting`)

بدلاً من فحص $2^{K-1}-1$ تقسيماً ممكناً لخاصية تحوي $K$ فئة، تبرهن نظرية فيشر أن التقسيم الأمثل لتقليل الخسارة التربيعية لخطوة نيوتن يقع حتماً على امتداد ترتيب الفئات وفق الإحصاء البسيط:

$$s_k = \frac{G_k}{H_k + \lambda}, \qquad G_k = \sum_{i \in C_k} g_i, \quad H_k = \sum_{i \in C_k} h_i$$

وبمجرد فرز الفئات $k \in \{1, \dots, K\}$ تصاعدياً حسب $s_k$، تتحول المشكلة الأسية إلى مسح خطي بتعقيد $O(K \log K)$ فقط دون أي انفجار في الأعمدة!

### 2. شرط الرتابة الصارم (`Monotonicity Constraint Invariant`)

لخاصية خطر موجبة الاتجاه (مثل نسبة الدين إلى الدخل `DTI`) يضمن قيد الرتابة `+1` أن أي زيادة موجبة $\Delta > 0$ مع تثبيت بقية الخصائص لا تخفض احتمالية التعثر أبداً:

$$\forall x,\ \forall \Delta > 0: \qquad \hat{p}\bigl(x_{\text{DTI}} + \Delta, x_{- \text{DTI}}\bigr) \ge \hat{p}\bigl(x_{\text{DTI}}, x_{- \text{DTI}}\bigr)$$

تفرض مكتبة `LightGBM` هذا الشرط هندسياً أثناء بناء كل انقسام بتقييد أوزان الأوراق الفرعية بحيث لا تتقاطع حدود الفروع اليسرى واليمنى.

### 3. تقريب التوزيع الخلفي البايزي في الشبكات الملائمة للبيانات المسبقة (`PFNs / TabPFN v2`)

تتعلّم شبكة **`TabPFN v2`** بالتدريب المسبق على ملايين مجموعات البيانات الاصطناعية المولّدة من نماذج سببية هيكلية (`Structural Causal Models`) تقريب التوزيع التنبؤي الخلفي (`Posterior Predictive Distribution`) مباشرةً في تمريرة أمامية واحدة دون أي تدريب بالانحدار التدرجي على بياناتك:

$$q_\theta\bigl(y_{\text{test}} \mid x_{\text{test}}, \mathcal{D}_{\text{train}}\bigr) \approx p\bigl(y_{\text{test}} \mid x_{\text{test}}, \mathcal{D}_{\text{train}}\bigr) = \int p(y_{\text{test}} \mid x_{\text{test}}, \phi)\, p(\phi \mid \mathcal{D}_{\text{train}})\, d\phi$$

---

## 3. أعطال النماذج الجدولية الحديثة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تطبيق `OneHotEncoder` على أعمدة فئوية عالية التعدد** | تضخّم الأعمدة بأكثر من `20x` وتباطؤ التدريب وانقسامات غير متوازنة | إرسال متجهات متفرقة (`Sparse`) بدلاً من نوع `pandas.Categorical` | تمرير الأعمدة الفئوية بصيغة `category` إلى `LightGBM` مع `cat_smooth` و`min_data_per_group` |
| **2. التعويض بالمتوسط أو الوسيط لقيم مفقودة `MNAR`** | هبوط `PR-AUC` بأكثر من `0.05` ومزج الحالات الخطرة مع الآمنة | افتراض أن الفقدان عشوائي (`MCAR`) وإخفاء إشارة عدم وجود ملف ائتماني | تمرير `NaN` مباشرةً إلى `LightGBM` أو `HistGradientBoosting` ليستغل التوجيه الأصيل |
| **3. انقلابات غير رتيبة في نماذج الائتمان والتسعير** | رفض تنظيمي واستغلال عكسي (`Gaming`) من المستخدمين | ملاءمة الشجرة غير المقيدة لجيوب ضوضاء محلية في البيانات | تفعيل `monotone_constraints` واختبار `0` انتهاكات آلياً في `pytest` قبل كل إصدار |
| **4. تشغيل `TabPFN v2` على مئات الآلاف من الصفوف أو `CPU` بزمن صارم** | نفاد الذاكرة أو تجاوز مهلة `SLA` بعشرات الأضعاف | تجاهل تعقيد الانتباه داخل السياق في المحولات الجدولية | تمرير مواصفات الحمل عبر بوابة `TabPFNRegimeRequest` للتحويل التلقائي إلى `LightGBM` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسمين التشخيصيين المدمجين (`image/png`)** لمنحنى التحقق من الرتابة ومنحنى كفاءة العينات (`N in [120, 300, 800, 2000]`)، وتجربة سياسة قرار `TabPFN v2` والخلية الاختيارية المقفلة (`RUN_TABPFN_LIVE = False`)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/modern_tabular_playbook.py --out /tmp/sdc_t02_s06b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_modern_tabular_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [LightGBM Documentation — Advanced Topics (Optimal Categorical Split & Monotonic Constraints)](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html) — الشرح الرسمي لفرز فيشر للفئات والقيود الرتيبة في `LightGBM`.
- [scikit-learn — Monotonic Constraints in HistGradientBoosting](https://scikit-learn.org/stable/auto_examples/ensemble/plot_monotonic_constraints.html) — مثال تطبيقي رسمي لإزالة الانقلابات غير الرتيبة في الأشجار الهستوغرامية.
- [Nature (2025) — Accurate Predictions on Small Data with a Tabular Foundation Model (TabPFN v2)](https://www.nature.com/articles/s41586-024-08328-6) — الورقة العلمية المرجعية لنموذج `TabPFN v2` والتعلّم داخل السياق للبيانات الجدولية.
- [Prior Labs — TabPFN Official GitHub Repository](https://github.com/PriorLabs/TabPFN) — المستودع الرسمي المفتوح ووثائق التشغيل وحدود النطاق لنموذج `TabPFN v2`.
- [arXiv (2025) — TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564) — توسيع النماذج التأسيسية الجدولية إلى عشرات الآلاف من الصفوف.
- [CatBoost Official Documentation](https://catboost.ai/docs/en/) — مرجع الترميز الفئوي المرتّب والأشجار المتماثلة في `CatBoost`.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — XGBoost Part 1: Regression](https://www.youtube.com/watch?v=OtD8wVaFm6E) *(EN — شرح بصري دقيق لبناء أشجار التعزيز الحديثة وتنظيم $\lambda$ و$\gamma$)*.
- [StatQuest — XGBoost Part 2: Classification](https://www.youtube.com/watch?v=8b1JEDvenQU) *(EN — التوسّع في تعزيز التصنيف والاحتمالات واستخدام الهيسيان)*.

---

[المحطة السابقة: نماذج الأشجار والتعزيز](../06-tree-ensembles-and-boosting/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ضبط المعاملات الفائقة والتحقق المتقاطع](../07-hyperparameter-tuning-and-cv/README.md)
