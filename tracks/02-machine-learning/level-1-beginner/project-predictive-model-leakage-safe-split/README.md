[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة السابقة: مقاييس التقييم وخطوط الأساس](../05-metrics-and-baselines/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)

---

# مشروع المستوى المبتدئ — `Predictive model with leakage-safe split` | نموذج تنبؤي بتقسيم آمن من التسرب

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`02-machine-learning`) — مشروع المستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **480 دقيقة (`8 ساعات`)** (`90 د` عقد نقطة التنبؤ `PredictionPointContract` والبيانات الزمنية متعددة الكيانات + `120 د` مقسّمات `StratifiedGroupKFold` و`PurgedEmbargoedTimeSeriesSplit` وتدقيق التسرب + `150 د` خط `ColumnTransformer` بمؤشرات `MNAR` و`TargetEncoder` العابر للطيات و`SplineTransformer` وضبط عتبة التكلفة + `120 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` معيارية عبر `starter/pyproject.toml` مع اختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المبتدئ (`01` إلى `05`) |
| **الحزم الفعلية** | `numpy>=1.26`، `pandas>=2.2`، `scikit-learn>=1.5`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/leakage_safe_pkg/`](starter/leakage_safe_pkg/__init__.py) · [`starter/run_capstone.py`](starter/run_capstone.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يدمج هذا المشروع الختامي المهارات الخمس للمستوى المبتدئ في حزمة جدولية إنتاجية واحدة (`leakage_safe_pkg`) للتنبؤ بتسرب العملاء (`Customer Churn`)، مع القضاء التام على العيب الكلاسيكي لترميز الهدف داخل الطية (`In-Fold Target Encoding`) وعلى جميع مصادر التسرب الزمني والكياني:

1. **بيانات زمنية متعددة الكيانات مع فخاخ تسرب مدمجة (`dataset.py`):** مولّد حتمي ينتج `1,200` صفاً لعدد `150` كياناً عبر `8` فترات زمنية، يجمع قيماً مفقودة بآلية `MNAR` تحمل إشارة خطر حقيقية، وقيم إنفاق مالي شاذة، وعموداً فئوياً عالي التعددية (`merchant_cluster`)، وساعة حدث دورية (`event_hour`)، إضافةً إلى عمودَي فخ تسرب ما بعد الحدث (`post_churn_exit_survey_score` و`post_event_refund_issued`).
2. **عقد نقطة التنبؤ الصارم (`contracts.py`):** نموذج `Pydantic v2` غير قابل للتعديل (`PredictionPointContract`) يرفض برمجياً أي عمود ما بعد الحدث أو معرّف كيان أو هدف قبل دخول الميزات إلى التدريب، إلى جانب `CostMatrixConfig` لتعريف تكلفة الإنذار الكاذب وتكلفة تفويت التسرب.
3. **تقسيم آمن ومُدقَّق للكيانات والزمن (`splitter.py`):** يجمع بين `StratifiedGroupKFold` لمنع تكرار الكيانات، و`PurgedEmbargoedTimeSeriesSplit` الذي يفرض فجوة التطهير والحظر الصارمة (`<` وليست `<=`)، مع شريحة اختبار مستقبلية مقفلة (`Locked Future + Unseen-Entity Test`) تخضع لتدقيق آلي عبر `assert_leakage_free_split`.
4. **خط معالجة وتدريب خالٍ من التسرب (`pipeline.py`):** يدمج `ColumnTransformer` + `Pipeline` (`SimpleImputer(add_indicator=True)` و`RobustScaler` و`TargetEncoder` العابر للطيات عبر `StratifiedKFold(5)` و`OneHotEncoder(handle_unknown="ignore")` و`SplineTransformer` الدوري)، ويقارن `DummyClassifier` ضد `LogisticRegression` و`HistGradientBoostingClassifier` مع ضبط عتبة التكلفة $\tau^*$ على شريحة التحقق فقط وتقييمها على الاختبار المقفل.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **حماية نقطة التنبؤ (`Point-in-Time`)** | **`Pydantic v2` `PredictionPointContract`** يفصل الميزات المسموحة عن أعمدة ما بعد الحدث | عند التعامل مع مستودع بيانات مؤسسي أضف `Feature Store` يدعم `ASOF Join` زمني | سحب كل أعمدة جدول العملاء تلقائياً دون استبعاد استبيانات ما بعد الإلغاء أو الاسترداد |
| **بروتوكول التقسيم والتحقق** | **`StratifiedGroupKFold` + `PurgedEmbargoedTimeSeriesSplit` + اختبار مستقبلي غير مرئي** | إذا كانت الصفوف مستقلة تماماً دون كيانات أو زمن يكفي `StratifiedKFold` | استخدام `train_test_split` عشوائي يوزّع سجلات نفس العميل أو نفس الأسبوع بين التدريب والاختبار |
| **ترميز الفئات عالية التعددية** | **`TargetEncoder(cv=StratifiedKFold(5), smooth="auto")`** داخل `ColumnTransformer` | استخدم `OneHotEncoder` فقط للفئات منخفضة التعددية (`<= 15` فئة) | حساب قاموس `tier_encoding` على كامل `train_rows` ثم تحويلها به مباشرة (`In-Fold Leakage`) |
| **اختيار العتبة والتقييم النهائي** | **ضبط $\tau^*$ على `Validation` وفق $E[\text{Cost}(\tau)]$ وتقييم `PR-AUC` و`MCC` و`Cost` على `Locked Test`** | استخدم عتبة بايز مباشرة فقط بعد معايرة الاحتمالات والتأكد من انخفاض `Brier Score` | ضبط العتبة على شريحة الاختبار أو الاحتفاء بدقة `Accuracy` دون مقارنة مع `DummyClassifier` |

> **متى لا تستخدم هذه البنية؟ (`When NOT to Use`)**
> لا تستخدم خطوطاً جدولية كلاسيكية منفردة على ذاكرة جهاز واحد إذا تجاوزت البيانات مئات الملايين من الصفوف المتدفقة بالثانية أو كانت المدخلات نصوصاً حرة وصوراً غير مهيكلة؛ في تلك الحالات انقل هندسة الخصائص الزمنية إلى محرك موزع (`DuckDB`/`Spark`/`Polars` مع `ASOF Join`) واعتمد نماذج لغوية أو بصرية متخصصة، مع الإبقاء على نفس قواعد `PredictionPointContract` وفجوة الحظر الزمنية الصارمة.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    GEN["1. dataset.py<br/>1200 صف / 150 كيان + فخاخ تسرب"] --> CON["2. contracts.py<br/>PredictionPointContract (رفض ما بعد الحدث)"]
    CON --> SPL["3. splitter.py<br/>StratifiedGroupKFold + PurgedEmbargo + Locked Test"]
    SPL --> PIP["4. pipeline.py<br/>ColumnTransformer (MNAR + OOF TargetEncoder + Robust + Periodic Spline)"]
    PIP --> MOD["5. Models & Validation Cost Tuning<br/>Dummy vs Logistic vs HistGB -> tau* على Validation"]
    MOD --> EVAL["6. Locked Future/Unseen-Entity Test<br/>PR-AUC + ROC-AUC + MCC + LogLoss + Brier + Business Cost"]
```

### المعادلات الإلزامية لمنع التسرب وتقييم الأعمال

1. **شرط فجوة التطهير والحظر الصارمة (`Strict Purged & Embargoed Temporal Split`):**
   يجب أن يتحقق التباين الصارم (`<` وليس `<=`) بين أحدث زمن تدريبي وأقدم زمن تحقق أو اختبار بعد إضافة أفق التسمية $H$ وفجوة الحظر $E$:

$$\max(t_{\text{train}}) + H + E < \min(t_{\text{eval}}), \qquad \mathcal{E}_{\text{train}} \cap \mathcal{E}_{\text{eval}} = \emptyset$$

2. **دالة التكلفة المتوقّعة وضبط العتبة على التحقق فقط:**
   نضبط العتبة $\tau^*$ على شريحة التحقق `Validation` وحدها، ثم نجمّدها ونقيس التكلفة النهائية على شريحة الاختبار المقفلة:

$$E[\text{Cost}(\tau)] = C_{FP}\cdot \text{FP}(\tau) + C_{FN}\cdot \text{FN}(\tau), \qquad \tau^* = \arg\min_{\tau} E[\text{Cost}_{\text{val}}(\tau)]$$

---

## 3. أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب هدف داخل الطية (`In-Fold Target Encoding`)** | فجوة هائلة بين دقة التدريب والاختبار وتضخّم وزن العمود الفئوي | تحويل `train` بمتوسطات محسوبة من نفس `train` بما فيها الصف نفسه | استخدام `TargetEncoder(cv=StratifiedKFold(5), smooth="auto")` وإثبات ثبات التدريب عند عكس تسميات الاختبار |
| **2. تسرّب أعمدة ما بعد الحدث** | `ROC-AUC = 0.99` أثناء التطوير وانهيار كامل في الإنتاج | تضمين `post_churn_exit_survey_score` أو `post_event_refund_issued` في التدريب | تمرير البيانات دائماً عبر `PredictionPointContract.extract_safe_features()` |
| **3. تداخل زمني على الحدود (`<=`) أو تداخل كيانات** | أداء مبالغ فيه في التحقق بسبب حفظ بصمة نفس الحساب | استخدام `<=` في الحد الزمني أو `train_test_split` عشوائي | فرض `assert_leakage_free_split()` بصرامة `<` وفحص `shared_entities == 0` |
| **4. تعطل الاستدلال عند فئة جديدة أو صف فارغ** | أخطاء `ValueError` أو `NaN` في خدمة التنبؤ | غياب `handle_unknown="ignore"` أو غياب `SimpleImputer` | تغليف جميع التحويلات داخل `ColumnTransformer` واحد واختباره بصفوف إجهاد |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة جدولية متعددة الملفات جاهزة للتشغيل والتوسيع:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها ومجموعة التطوير (`PEP 735`).
- [`starter/leakage_safe_pkg/dataset.py`](starter/leakage_safe_pkg/dataset.py) — مولّد البيانات الزمنية متعددة الكيانات وفخاخ التسرب.
- [`starter/leakage_safe_pkg/contracts.py`](starter/leakage_safe_pkg/contracts.py) — عقد `PredictionPointContract` ومصفوفة التكلفة `CostMatrixConfig`.
- [`starter/leakage_safe_pkg/splitter.py`](starter/leakage_safe_pkg/splitter.py) — `StratifiedGroupKFold` و`PurgedEmbargoedTimeSeriesSplit` ومدقّق التسرب.
- [`starter/leakage_safe_pkg/pipeline.py`](starter/leakage_safe_pkg/pipeline.py) — خط `ColumnTransformer` ومقارنة النماذج وإثبات انعدام تسرب الترميز الهدف.
- [`starter/run_capstone.py`](starter/run_capstone.py) — نقطة التشغيل الموحّدة من الطرفية.

```bash
# التشغيل الكامل لخط المشروع وتقرير التدقيق والتقييم المقفل
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 starter/run_capstone.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **عقد نقطة التنبؤ ومنع أعمدة ما بعد الحدث** | 25% | رفض `PredictionPointContract` لأي عمود تسرب ما بعد الحدث أو هدف أو معرّف كيان |
| **التقسيم الآمن للكيانات والزمن (`Purge + Embargo`)** | 25% | `shared_entities == 0` وتحقق `max_train + H + embargo < min_eval` في كل الطيات والاختبار المقفل |
| **المعالجة الخالية من التسرب (`OOF TargetEncoder` + `MNAR` + `Spline`)** | 25% | تطابق بتّي لترميز التدريب عند عكس تسميات الاختبار وصمود خط الإنتاج أمام الفئات الجديدة و`NaN` |
| **التفوق على `DummyClassifier` في `PR-AUC` وتكلفة الأعمال والاختبارات** | 25% | تفوق `LogisticRegression` و`HistGradientBoosting` في `PR-AUC` وخفض التكلفة بأكثر من `35%` واجتياز `pytest` بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) — الشارة الرقمية الرسمية الموثّقة من `IBM SkillsBuild` في أساسيات الذكاء الاصطناعي بعد إتمام المستوى المبتدئ.
- [scikit-learn — TargetEncoder Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) — التوثيق الرسمي للترميز الهدف العابر للطيات.
- [scikit-learn — Pipelines & ColumnTransformer (Compose)](https://scikit-learn.org/stable/modules/compose.html) — دمج التحويلات الرقمية والفئوية والدورية داخل خط واحد خالٍ من التسرب.
- [scikit-learn — Cost-Sensitive Learning & Threshold Tuning](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html) — ضبط عتبة القرار وفق مصفوفة التكلفة دون تسرّب.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] نشر حزمة `leakage_safe_pkg` على GitHub مع عرض جدول المقارنة على الاختبار المقفل وتقرير تدقيق التسرب.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)
