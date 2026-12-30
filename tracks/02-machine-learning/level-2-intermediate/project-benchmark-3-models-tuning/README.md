[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المحطة السابقة: قابلية التفسير وتحليل الأخطاء](../10-explainability-and-error-analysis/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `Benchmark 3 models with tuning` | مقارنة معيارية لثلاثة نماذج مع الضبط

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`02-machine-learning`) — مشروع المستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **720 دقيقة (`12 ساعة`)** (`120 د` بناء بيانات مختلة `~4%` متعددة الكيانات مع فصل صارم للكيانات + `180 د` مقارنة ثلاث عائلات نماذج على طيّات `StratifiedGroupKFold` متطابقة وضبط `Optuna TPE+MedianPruner` + `180 د` معايرة `CalibratedClassifierCV` وضبط عتبة التكلفة عبر `TunedThresholdClassifierCV` + `120 د` تفسير `TreeSHAP` الدقيق وتحليل شرائح الخطأ `Pydantic v2` + `120 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` معيارية عبر `starter/pyproject.toml` مع اختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المتوسط (`06` و`06b` و`07` إلى `10`) |
| **الحزم الفعلية** | `numpy>=1.26`، `pandas>=2.2`، `scikit-learn>=1.5`، `lightgbm>=4.5`، `optuna>=4.0`، `shap>=0.46`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [AWS Certified AI Practitioner (AIF-C01)](https://aws.amazon.com/certification/certified-ai-practitioner/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/benchmark_pkg/`](starter/benchmark_pkg/__init__.py) · [`starter/benchmark_pkg/run_benchmark.py`](starter/benchmark_pkg/run_benchmark.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يدمج هذا المشروع الختامي كل مهارات المستوى المتوسط (`06` و`06b` و`07` و`08` و`09` و`10`) في حزمة مقارنة معيارية إنتاجية متعددة الملفات (`benchmark_pkg`) لحل مسألة تصنيف مخاطر ائتمانية غير متوازنة (`~4%` إيجابي) دون أي تسرّب بيانات أو كيانات:

1. **بيانات مختلة متعددة الكيانات ومختلطة الأنواع (`dataset.py`):** مولّد حتمي ينتج `2,000` صفاً (`400` كياناً × `5` سجلات، نسبة إيجابية `~4%`) تجمع ميزات رقمية مختلطة المقاييس (`avg_ticket_sar` و`utilization_ratio`) وأعمدة فئوية وقيماً مفقودة (`4%`) وشريحة عملاء ضعيفة مخفية (`new_thin_file`)، مقسّمة عبر `StratifiedGroupKFold` إلى `train_val` (`75%`) و**اختبار مقفل (`25%`)** مع تحقق آلي من انعدام تداخل الكيانات (`shared_entity_count == 0`).
2. **مقارنة عادلة لثلاث عائلات نماذج + ضبط `Optuna` (`models_and_hpo.py`):** تقييم ثلاث عائلات حقيقية فوق نفس بصمة طيّات `StratifiedGroupKFold(4)` بالضبط (`fold_signature` موحّدة) داخل `ColumnTransformer` خالٍ من التسرب:
   - `LogisticRegression` منتظم (`SimpleImputer(add_indicator=True)` + `StandardScaler` + `OneHotEncoder`)،
   - `RandomForestClassifier(n_jobs=1)` داخل `Pipeline`،
   - **`LGBMClassifier(n_jobs=1, verbose=-1)`** مضبوط عبر **`Optuna` (`TPESampler(seed=42)` + `MedianPruner`)** لتعظيم `PR-AUC`.
3. **معايرة الاحتمالات وضبط عتبة التكلفة دون تسرّب (`calibration_and_threshold.py`):** مقارنة **`CalibratedClassifierCV`** (`sigmoid` ضد `isotonic`) على توقعات خارج الطيّة في `train_val` فقط، ثم ضبط عتبة التكلفة غير المتماثلة (`FP=1` مقابل `FN=20`) حصرياً عبر **`TunedThresholdClassifierCV`** داخل `train_val` قبل إجراء تقييم وحيد نزيه على الاختبار المقفل (`Brier` و`ECE` و`Expected Cost`).
4. **تفسير `TreeSHAP` الدقيق وتشخيص أسوأ شريحة (`explain_and_slice.py`):** استخراج قيم **`shap.TreeExplainer`** على `LightGBM` والتحقق من خاصية الجمعية بدقة `< 1e-5`، مع محرّك **تحليل شرائح الخطأ (`Cohort Error Slicing`)** المغلَّف بعقد **`Pydantic v2` (`BenchmarkReport`)** لاكتشاف تدهور شريحة `new_thin_file`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **بروتوكول المقارنة بين العائلات** | **طيّات `StratifiedGroupKFold` متطابقة (`fold_signature` واحدة) و`ColumnTransformer` داخل كل طيّة** | إذا كانت الصفوف مستقلة زمنياً وكيانياً تماماً يكفي `StratifiedKFold` | مقارنة نماذج على تقسيمات مختلفة أو تقييس البيانات قبل تقسيم الطيّات |
| **ضبط المعاملات الفائقة (`HPO`)** | **`Optuna` مع `TPESampler` و`MedianPruner` على `LightGBM`** | استخدم `HalvingRandomSearchCV` إذا رغبت بحزمة `scikit-learn` وحدها | تشغيل `GridSearchCV` شامل على `6+` معاملات أو ضبط المعاملات على الاختبار |
| **معايرة الاحتمالات وعتبة القرار** | **`CalibratedClassifierCV` + `TunedThresholdClassifierCV` داخل `train_val` وتقييم وحيد على `Locked Test`** | اختر `method="isotonic"` فقط عند آلاف الحالات الإيجابية في شريحة المعايرة | تثبيت العتبة عند `0.50` في بيانات `~4%` أو ضبط العتبة على شريحة الاختبار |
| **التفسير والتدقيق قبل الإطلاق** | **Exact `shap.TreeExplainer` + تقرير شرائح خطأ `Pydantic v2` (`FNR` و`Brier` لكل شريحة)** | أضف اختبار عدم التفاوت التنظيمي للسمات المحمية قانونياً عند النشر المالي | نشر النموذج اعتماداً على `ROC-AUC` الكلي دون فحص `TreeSHAP` وشرائح الضعف |

> **متى لا تستخدم مقارنة نماذج متعددة مع `Optuna`؟**
> لا تبدأ بضبط `Optuna` ومقارنة ثلاث عائلات معقدة قبل بناء خط أساس نظيف وسريع (`Dummy` + `LogisticRegression`) والتحقق من جودة التسميات وخلوها من التسرب! كذلك في المجموعات الصغيرة جداً (`< 400` صف) قد يضيف ضبط `Optuna` المكثف تبايناً وتحيز اختيار أكبر من المكسب الفعلي — ابدأ دائماً بهندسة الميزات وتدقيق البيانات أولاً.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DS["1. dataset.py<br/>2000 صف (~4% إيجابي) / 400 كيان<br/>Train_Val (75%) + Locked Test (25%)"] --> HPO["2. models_and_hpo.py<br/>StratifiedGroupKFold(4) موحد<br/>Logistic vs RF vs LightGBM+Optuna"]
    HPO --> CAL["3. calibration_and_threshold.py<br/>CalibratedClassifierCV (Sigmoid/Isotonic)<br/>+ TunedThresholdClassifierCV على Train_Val"]
    CAL --> EXP["4. explain_and_slice.py<br/>Exact TreeSHAP (< 1e-5)<br/>+ Cohort Slicing -> BenchmarkReport"]
```

### المعادلات الحاكمة للتقييم العادل والتكلفة والجمعية

1. **عدالة المقارنة وعزل الكيانات:** جميع العائلات الثلاث تتقاسم نفس تقسيمات `StratifiedGroupKFold` دون أي كيان مشترك مع الاختبار المقفل:

$$\mathcal{G}_{\text{train\_val}} \cap \mathcal{G}_{\text{test}} = \emptyset, \qquad \forall m \in \{\text{Logistic},\, \text{RF},\, \text{LightGBM}\}:\ \text{sig}(\text{Folds}_m) = \text{sig}_0$$

2. **العتبة الاقتصادية ومسلّمة جمعية `TreeSHAP`:** يُضبط قرار التكلفة غير المتماثلة على `train_val` فقط، وتتحقق جمعية `TreeSHAP` على كل صف في الاختبار المقفل:

$$\tau^* = \arg\min_{\tau \in (0,1)} \frac{C_{FP}\cdot \text{FP}_{\text{cv}}(\tau) + C_{FN}\cdot \text{FN}_{\text{cv}}(\tau)}{N_{\text{cv}}}, \qquad \max_{x \in X_{\text{test}}} \left| \phi_0 + \sum_{j=1}^{d} \phi_j(x) - f(x) \right| < 10^{-5}$$

---

## 3. أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب الكيانات عبر الطيّات أو الاختبار** | قفزة وهمية في `OOF PR-AUC` وهبوط حاد على العملاء الجدد | استخدام `StratifiedKFold` العادي بدلاً من `StratifiedGroupKFold` | فرض `StratifiedGroupKFold` والتحقق الآلي من `shared_entity_count == 0` |
| **2. عدم توحيد طيّات المقارنة بين النماذج** | تفوّق غير متكرر لنموذج واحد بسبب حظ التقسيم | إعادة استدعاء `train_test_split` ببذور مختلفة لكل عائلة | تثبيت مصفوفة الطيّات والتحقق من `identical_folds_verified == True` |
| **3. ضبط العتبة أو المعايرة على `Locked Test`** | تكلفة أعمال منخفضة زيفاً في التقرير | تداخل بيانات الاختيار مع بيانات التقييم النهائي | حصر `CalibratedClassifierCV` و`TunedThresholdClassifierCV` داخل `train_val` فقط |
| **4. إغفال تدهور شريحة عملاء صغيرة (`new_thin_file`)** | شكاوى أعمال رغم قوة `PR-AUC` الكلي | عدم تفكيك الأخطاء السالبة الكاذبة (`FNR`) حسب الشريحة | تشغيل `Cohort Error Slicing` آلياً وتوثيق `worst_cohort` في `BenchmarkReport` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة جدولية متعددة الملفات جاهزة للتشغيل والتوسيع:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها ومجموعة التطوير (`PEP 735`).
- [`starter/benchmark_pkg/dataset.py`](starter/benchmark_pkg/dataset.py) — مولّد البيانات المختلة (`~4%`) متعددة الكيانات والتقسيم المقفل.
- [`starter/benchmark_pkg/models_and_hpo.py`](starter/benchmark_pkg/models_and_hpo.py) — مقارنة العائلات الثلاث على نفس `StratifiedGroupKFold` وضبط `Optuna TPE + MedianPruner`.
- [`starter/benchmark_pkg/calibration_and_threshold.py`](starter/benchmark_pkg/calibration_and_threshold.py) — `CalibratedClassifierCV` (`sigmoid` ضد `isotonic`) و`TunedThresholdClassifierCV`.
- [`starter/benchmark_pkg/explain_and_slice.py`](starter/benchmark_pkg/explain_and_slice.py) — `shap.TreeExplainer` الدقيق وتقرير شرائح الخطأ `Pydantic v2` (`BenchmarkReport`).
- [`starter/benchmark_pkg/run_benchmark.py`](starter/benchmark_pkg/run_benchmark.py) — نقطة التشغيل الموحّدة من الطرفية.

```bash
# التشغيل الكامل لحزمة المقارنة المعيارية وإصدار BenchmarkReport
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 starter/benchmark_pkg/run_benchmark.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **عدالة الطيّات وعزل الكيانات (`StratifiedGroupKFold`)** | 25% | `shared_entity_count == 0` وتطابق `fold_signature` عبر جميع العائلات الثلاث |
| **ضبط `Optuna` (`TPE + MedianPruner`) لنموذج `LightGBM`** | 25% | استكشاف فضاء المعاملات بنجاح وتفوّق العائلات الشجرية/المضبوطة بمؤشر `OOF PR-AUC` |
| **معايرة الاحتمالات وضبط عتبة التكلفة دون تسرّب** | 25% | تقييم `sigmoid` و`isotonic` و`TunedThresholdClassifierCV` على `train_val` فقط وخفض تكلفة `Locked Test` |
| **جمعية `TreeSHAP` الدقيقة وتقرير شرائح الخطأ و`pytest`** | 25% | `treeshap_max_additivity_error < 1e-5` وكشف شريحة الضعف واجتياز [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [AWS Certified AI Practitioner (AIF-C01)](https://aws.amazon.com/certification/certified-ai-practitioner/) — الشهادة المهنية الموصى بها بعد إتمام المستوى المتوسط؛ تغطي أساسيات تعلّم الآلة وتقييم النماذج والذكاء المسؤول.
- [Optuna Official Tutorial — Efficient Optimization Algorithms (TPE & Pruning)](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html) — الدليل الرسمي لخوارزميات `TPESampler` و`MedianPruner`.
- [scikit-learn — Probability Calibration User Guide](https://scikit-learn.org/stable/modules/calibration.html) — المرجع الرسمي لمعايرة `Platt Sigmoid` و`Isotonic`.
- [scikit-learn — TunedThresholdClassifierCV Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) — توثيق ضبط عتبة القرار عبر التحقق المتقاطع.
- [SHAP Official Reference — TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) — المرجع الرسمي لقيم `TreeSHAP` الدقيقة لنماذج `LightGBM`.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] نشر حزمة `benchmark_pkg` على GitHub مع لوحة المقارنة المعيارية وتقرير المعايرة و`TreeSHAP` وشرائح الخطأ.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
