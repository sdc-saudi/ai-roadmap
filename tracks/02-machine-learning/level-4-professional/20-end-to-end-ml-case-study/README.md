[المحطة السابقة: حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: حزمة التحقق القابلة للتكرار](../project-reproducible-model-validation-package/README.md)

---

# المحطة 20 — `End-to-end ML case study` | دراسة حالة شاملة لتعلّم الآلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/20-end-to-end-ml-case-study/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` تشخيصية مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`30 د` تصميم دورة حياة نظام `B2B/FinTech` الكاملة ومعادلات البوتستراب المزدوج و`PSI` و`KS` والتنبؤ التوافقي + `65 د` مختبر شامل لبيانات `3,200` صف بتقسيم زمني معزول الكيانات ومقارنة `@champion` ضد `@challenger` مع المعايرة و`MAPIE v1` و`TreeSHAP` و`Fairlearn` وإجهاد الانحراف وتسجيل `MLflow 3.x SQLite` المعزول + `45 د` تحدي المتعلّم `# TODO` لبناء بوابة قرار الترقية المزدوجة + `40 د` بوابة `pytest` وتوليد الرسوم) |
| **المتطلبات السابقة** | [المحطة 18 — حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md) |
| **الحزم الفعلية** | `numpy`، `pandas`، `scipy`، `scikit-learn`، `lightgbm`، `shap`، `fairlearn`، `mapie`، `mlflow-skinny`، `matplotlib`، `pydantic` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/e2e_churn_case_study.py`](examples/e2e_churn_case_study.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_e2e_case_study_checkpoint.py`](tests/test_e2e_case_study_checkpoint.py) |

> **ربط معماري مع مراقبة الانحراف الحية (`MLOps`):** تدمج هذه المحطة **التحقق الإنتاجي في وضع الظل قبل النشر (`Pre-Deployment Champion-vs-Challenger Offline Shadow Validation`)** مع فحص إجهاد التوزيع عبر `10-Quantile PSI` و`KS` مباشرةً داخل دورة حياة تعلّم الآلة الكاملة. أما تشغيل لوحات المراقبة المستمرة للانحراف والتنبيهات الآلية وإعادة التدريب على حركة المرور الحية بعد النشر فتفصّله المحطة المخصصة في مسار `MLOps`: [المسار 08 / المحطة 12 — المراقبة واكتشاف الانحراف (`Monitoring and Drift Detection`)](../../../08-mlops-deployment/level-3-advanced/12-monitoring-and-drift-detection/README.md).

---

## 1. المشكلة الهندسية والقرار المعماري

تُختبر هندسة تعلّم الآلة الحقيقية حين تجمع جميع المهارات المتفرقة في قرار إطلاق واحد عالي المسؤولية: **التنبؤ بتسرّب حسابات منصة تقنية مالية (`B2B/FinTech Churn`)** وتحديد ما إذا كان نموذج التحدي الجديد (`@challenger`) يستحق استبدال النموذج العامل (`@champion`) عبر بوابة ظل قبل النشر (`Offline Shadow Validation Gate`).

توحّد هذه المحطة كامل مسار تعلّم الآلة في خط إنتاجي خالٍ من التسرب داخل [`examples/e2e_churn_case_study.py`](examples/e2e_churn_case_study.py):

1. **بيانات واقعية وتقسيم زمني معزول الكيانات (`Entity-Disjoint Temporal Split`):** `3,200` صف داخل التوزيع (`1,920` تدريب، `640` معايرة، `640` اختبار مقفل) بالإضافة إلى `600` صف في شريحة إجهاد منزاحة التوزيع (`Shifted Stress Cohort`)، مع قيم مفقودة، وميزات عددية ملتوية، ومتغيرات فئوية، ومعرّفات حسابات غير متداخلة، وترتيب زمني صارم يمنع تسرب الكيانات أو المستقبل.
2. **معالجة خالية من التسرب ومنافسة `@champion` ضد `@challenger`:** خط `ColumnTransformer` يُدرَّب حصرياً على بيانات التدريب، يواجه فيه نموذج الأساس المنظّم **`@champion` (`LogisticRegression`)** نموذج تعزيز التدرج **`@challenger` (`LGBMClassifier(n_jobs=1, verbose=-1)`)**.
3. **معايرة الاحتمالات والتنبؤ التوافقي والتكلفة الاقتصادية:** تطبيق **`CalibratedClassifierCV`** (`method="sigmoid"` عبر `FrozenEstimator`) و**`MAPIE v1` (`SplitConformalClassifier`)** وضبط عتبة التكلفة غير المتماثلة (`FN=120` مقابل `FP=15`) حصرياً داخل نافذة المعايرة (`cal`) ثم التقييم النزيه على الاختبار المقفل (`Locked Test`).
4. **التفسير الدقيق وتدقيق أسوأ شريحة:** التحقق من الخاصية الجمعية الدقيقة لقيم **`shap.TreeExplainer`** (`max_additivity_error < 1e-5`) مع محرّك آلي لتدقيق شرائح الخطأ التشغيلية (`onboarding_segment`) يكشف أعلى معدل سلبية كاذبة (`FNR`) على شريحة `new_thin_file`.
5. **بوابة العدالة الشرائحية (`Fairlearn MetricFrame`):** قياس فجوة تساوي الاحتمالات (`EOD`) والتكافؤ الديموغرافي (`DPD`) عبر الأقاليم المحمية (`region_group`) للتأكد من خلو قرارات الترقية من الانحياز الشرائحي.
6. **اختبار إجهاد الانحراف (`10-Quantile PSI + Tie-Safe KS`):** مقارنة ميزات التدريب ضد الاختبار المقفل (ضمن التوزيع: `PSI < 0.15`) وضد شريحة الإجهاد المنزاحة (`PSI >= 0.25` مع `scipy.stats.ks_2samp` المقاوم للتكرارات) لإثبات حجب الترقية تلقائياً عند انحراف التوزيع.
7. **قرار الترقية الإحصائي بالبوتستراب المزدوج وتسجيل `MLflow 3.x SQLite` المعزول:** حساب فترة الثقة `95%` بالبوتستراب المزدوج لكل من $\Delta\text{PR-AUC}$ و$\Delta\text{Brier}$، ثم توثيق التشغيل وبيان الترقية (`JSON Manifest`) في قاعدة `MLflow SQLite` مؤقتة معزولة دون ترك أي ملفات `mlruns/` أو `mlflow.db` في المستودع.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مقارنة `@champion` ضد `@challenger`** | **فترة ثقة `95%` بالبوتستراب المزدوج على $\Delta\text{PR-AUC}$ و$\Delta\text{Brier}$ على اختبار زمني مقفل** | استخدم اختبار `McNemar` أو `DeLong` عند القياس على تصنيف ثنائي بعتبة ثابتة فقط دون احتمالات | ترقية `@challenger` اعتماداً على فرق رقمي واحد في `ROC-AUC` قد يكون ضمن الضوضاء العشوائية |
| **معايرة الاحتمالات وعدم اليقين** | **`CalibratedClassifierCV(sigmoid)` + `MAPIE v1 SplitConformalClassifier` داخل نافذة `cal` المعزولة** | استعمل `method="isotonic"` فقط عند توفر آلاف الحالات الإيجابية في نافذة المعايرة | تشغيل المعايرة أو اختيار عتبة التكلفة على بيانات الاختبار المقفل |
| **فحص الانحراف قبل النشر (`Shadow Stress`)** | **`10-Quantile PSI` بحدود فريدة مقاومة للتكرار + `scipy.stats.ks_2samp`** | أضف مسافة `Wasserstein` أو مراقبة متواصلة في `08/12` للبيانات عالية الأبعاد الحية | الاعتماد على تقسيم خطي متساوي العرض في `PSI` يفشل أمام الميزات الملتوية (`Lognormal`) |
| **توثيق قرار الظل (`Shadow Provenance`)** | **تسجيل معايير القرار وملف `JSON Manifest` داخل `MLflow 3.x SQLite` معزول** | اربط سجل نماذج مركزي مع ترقية عبر `Model Aliases` في مسار `08/06` لفرق الإنتاج المتعددة | تمرير ترقيات يدوية دون بصمة بيانات `SHA-256` أو سجل أسباب القبول والرفض |

> **متى توقف الترقية حتى مع تفوق `PR-AUC`؟**
> أوقف ترقية `@challenger` فوراً حتى لو ارتفع `PR-AUC` بمقدار `+0.08` إذا تحقق أي شرط من أربعة موانع إنتاجية: (1) تدهور المعايرة (`ECE > 0.06` أو عدم تحسن $\Delta\text{Brier}$) مما يفسد عتبة التكلفة المالية، أو (2) هبوط التغطية التوافقية تحت الأرضية المضمونة (`< 0.85`)، أو (3) خرق فجوة العدالة الشرائحية (`EOD > 0.10` أو `DPD > 0.10`) عبر مجموعات محمية، أو (4) ارتفاع `10-Quantile PSI >= 0.25` على حركة الظل مما يعني أن النموذج يُقيَّم على توزيع منزاح لا يمثل بيئة التدريب.

---

## 2. المعمارية والمعادلات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DATA["3,200 صف B2B/FinTech + 600 إجهاد<br/>Entity-Disjoint Temporal Split"] --> PREP["ColumnTransformer<br/>(Train-Only Fit)"]
    PREP --> CH["@champion: LogReg"]
    PREP --> CG["@challenger: LightGBM"]
    CH --> CAL["CalibratedClassifierCV (Sigmoid)<br/>+ MAPIE v1 SplitConformal (Cal Window)"]
    CG --> CAL
    CAL --> AUD["TreeSHAP (< 1e-5) + Worst-Slice FNR<br/>+ Fairlearn MetricFrame (EOD/DPD)"]
    AUD --> DRIFT["10-Quantile PSI + Tie-Safe KS<br/>(In-Dist Test vs Shifted Stress)"]
    DRIFT --> BOOT["Paired Bootstrap 95% CI<br/>(Delta PR-AUC & Delta Brier)"]
    BOOT --> GATE{"Shadow Promotion Gate<br/>+ Isolated MLflow 3.x SQLite"}
```

### 1. فترة الثقة بالبوتستراب المزدوج لفرق الأداء (`Paired Bootstrap Delta CI`)

لتقييم التفوق الإحصائي لنموذج التحدي $M_{\text{chall}}$ على النموذج العامل $M_{\text{champ}}$ على نفس عينات الاختبار المقفلة، نولّد $B$ عينة بوتستراب مزدوجة $\mathcal{I}_b$ ونحسب توزيع الفرق:

$$\Delta^{(b)} = \mathcal{M}\!\left(y_{\mathcal{I}_b},\; \hat{p}_{\text{chall}}(\mathcal{I}_b)\right) - \mathcal{M}\!\left(y_{\mathcal{I}_b},\; \hat{p}_{\text{champ}}(\mathcal{I}_b)\right), \qquad \text{CI}_{95\%}(\Delta) = \left[Q_{0.025}(\Delta),\; Q_{0.975}(\Delta)\right]$$

تُقبل الترقية إحصائياً فقط عندما يكون $Q_{0.025}(\Delta_{\text{PR-AUC}}) > 0$ و$Q_{0.975}(\Delta_{\text{Brier}}) < 0$ معاً.

### 2. مؤشر استقرار السكان العشري (`10-Quantile PSI`) وإحصائية `KS`

باستخدام حدود العشريات العشر من توزيع التدريب $E_k$ ونسب التوزيع الحالي $A_k$ مع حد حماية $\varepsilon = 10^{-4}$، وإحصائية كولموغوروف–سميرنوف بين دالتي التوزيع التجريبي $F_n$ و$G_m$:

$$\text{PSI} = \sum_{k=1}^{K} (A_k - E_k)\ln\!\left(\frac{\max(A_k, \varepsilon)}{\max(E_k, \varepsilon)}\right), \qquad D_{n,m} = \sup_{x} \left| F_n(x) - G_m(x) \right|$$

### 3. ضمان التغطية التوافقية (`Split Conformal Coverage`) وفجوة العدالة (`EOD`)

بمعايرة درجات عدم التوافق على نافذة مستقلة بحجم $n_{\text{cal}}$ عند مستوى مخاطرة $\alpha = 0.10$، وقياس فجوة تساوي الاحتمالات عبر المجموعات الحساسة $g \in \mathcal{G}$:

$$\mathbb{P}\!\left(Y_{\text{test}} \in \mathcal{C}_{1-\alpha}(X_{\text{test}})\right) \ge 1 - \alpha, \qquad \text{EOD} = \max\!\left(\max_{g,g'}\left|\text{TPR}_g - \text{TPR}_{g'}\right|,\; \max_{g,g'}\left|\text{FPR}_g - \text{FPR}_{g'}\right|\right)$$

---

## 3. أعطال دورة الحياة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تفاؤل وهمي في `PR-AUC` يختفي بعد النشر** | هبوط حاد في الدقة فور استقبال عملاء جدد | تداخل معرّفات الحسابات بين التدريب والاختبار أو خلط زمني | فرض `Entity-Disjoint Temporal Split` والتحقق برمجياً من انعدام التقاطع |
| **2. تكلفة أعمال مرتفعة رغم `ROC-AUC` ممتاز** | خسارة مالية مرتفعة عند عتبة `0.50` أو احتمالات غير موثوقة | غياب المعايرة الاحتمالية وتجاهل مصفوفة التكلفة غير المتماثلة | تطبيق `CalibratedClassifierCV(sigmoid)` وضبط العتبة على نافذة `cal` فقط |
| **3. خلل فئوي مخفي داخل المتوسط الكلي** | ارتفاع `FNR` في شريحة `new_thin_file` رغم جودة الأداء العام | الاكتفاء بالمتوسط الكلي وإهمال تدقيق الشرائح التشغيلية | تشغيل تدقيق الشرائح الآلي جنباً إلى جنب مع `shap.TreeExplainer` و`MetricFrame` |
| **4. ترقية نموذج أثناء انحراف توزيع مفاجئ** | انهيار التوقعات في الإنتاج رغم تفوق الاختبار التاريخي | عدم دمج بوابة `10-Quantile PSI + KS` داخل قرار الظل | حجب الترقية حتمياً متى تجاوز `max_psi >= 0.25` وتوجيه الحالة لإعادة المعايرة والتدريب |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لاستعراض **الشكل التشخيصي المدمج (`2×2 image/png`)** (توزيعات البوتستراب المزدوج $\Delta$، ومنحنى الموثوقية والتغطية التوافقية، وتكافؤ `Fairlearn MetricFrame`، وإجهاد `10-Quantile PSI`) ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/e2e_churn_case_study.py --out /tmp/sdc_t02_s20.png
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_e2e_case_study_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [Google — Rules of Machine Learning (End-to-End Best Practices)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد الهندسية المعيارية لبناء أنظمة تعلّم آلة ناضجة من صياغة المشكلة حتى التحقق والإطلاق.
- [Made With ML — Production ML Systems Guide](https://madewithml.com/) — منهجية عملية مفتوحة لربط هندسة البيانات بالتدريب والتقييم والاختبار الإنتاجي.
- [Evidently AI — Data Drift & ML Monitoring Guide](https://www.evidentlyai.com/ml-in-production/data-drift) — دليل تفصيلي لمقاييس `PSI` و`KS` واكتشاف انحراف الميزات والتنبؤات قبل النشر وبعده.
- [scikit-learn — Probability Calibration Guide](https://scikit-learn.org/stable/modules/calibration.html) — التوثيق الرسمي لمعايرة الاحتمالات (`Platt Sigmoid` و`Isotonic`) ومنحنيات الموثوقية.
- [Fairlearn — Assessment & MetricFrame User Guide](https://fairlearn.org/main/user_guide/assessment/index.html) — تقييم فجوات العدالة الشرائحية (`EOD` و`DPD`) عبر `MetricFrame`.
- [MAPIE Official Documentation — Conformal Prediction](https://mapie.readthedocs.io/en/stable/) — التوثيق الرسمي لمجموعات التنبؤ التوافقي المضمونة في `MAPIE v1`.
- [MLflow Official Docs — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) — توثيق تتبع التجارب وتسجيل تقارير المقارنة والمخرجات الإنتاجية.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN — مشروع إنتاجي متكامل يربط تجهيز البيانات والتدريب والتقييم وبوابات الإطلاق)*.
- [StatQuest — Machine Learning (قائمة تشغيل شاملة، 106 دروس)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN — المرجع التأسيسي لخوارزميات تعلّم الآلة وتعزيز التدرج والاختبارات الإحصائية)*.
- [Evidently AI — What Is ML Monitoring and Observability?](https://www.youtube.com/watch?v=Wfphz6TUikM) *(EN — شرح واضح لاكتشاف انحراف البيانات ومراقبة جودة النماذج قبل النشر وأثناء التشغيل)*.

---

[المحطة السابقة: حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المشروع الختامي: حزمة التحقق القابلة للتكرار](../project-reproducible-model-validation-package/README.md)
