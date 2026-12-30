[المحطة السابقة: صياغة المشكلة وسير عمل تعلّم الآلة](../01-problem-framing-and-ml-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md)

---

# المحطة 02 — `Dataset splits and leakage` | تقسيم البيانات ومنع تسرّب البيانات

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/02-dataset-splits-and-leakage/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/02-dataset-splits-and-leakage/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **105 دقيقة** (`25 د` مفاهيم التقسيم الطبقي والمجمّع والزمني بفاصل التطهير والحظر + `35 د` مقارنة مقسّمات `scikit-learn` وتسرّب المعالجة المسبقة + `25 د` تحدي `# TODO` لمدقق فجوة التطهير + `20 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 01 — صياغة المشكلة وسير عمل تعلّم الآلة](../01-problem-framing-and-ml-workflow/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/leakage_safe_splitter.py`](examples/leakage_safe_splitter.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_splits_leakage_checkpoint.py`](tests/test_splits_leakage_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يُعد **تسرّب البيانات (`Data Leakage`)** أخطر مصدر للأرقام المضلِّلة في تعلّم الآلة: يظهر النموذج في التقييم المتقاطع وكأنه يحقق `ROC-AUC = 0.80+` ثم ينهار فور مواجهة عملاء جدد أو أيام مستقبلية. يحدث هذا التسرّب عبر قناتين خفيتين في المشاريع الواقعية:
1. **تسرّب عبر حدود التقسيم (`Split-Boundary Leakage`):** توزيع سجلات نفس العميل بين التدريب والتحقق (`StratifiedKFold` على بيانات متعددة السجلات للكيان الواحد)، أو استخدام `TimeSeriesSplit` خام دون **تطهير لأفق التسمية (`Purge Window`)** ودون **فاصل حظر زمني صارم (`Strict Embargo Gap`)** مما يسمح بتداخل أحداث اليوم نفسه أو تسرّب المعلومات المستقبلية.
2. **تسرّب المعالجة المسبقة (`Preprocessing Fit-Before-Split Leakage`):** استدعاء `StandardScaler().fit(X_all)` أو اختيار الخصائص `SelectKBest` على كامل الجدول قبل التحقق المتقاطع، مما يضخّم دقة التحقق المتقاطع حتى على بيانات عشوائية لا تحتوي أي إشارة حقيقية!

بنهاية هذه المحطة ستبني وتتحقق عملياً مما يلي:
- فرض قاعدة عدم التداخل الصارمة على المجموعات ($G_{\text{train}} \cap G_{\text{val}} = \varnothing$) وقاعدة الترتيب الزمني الصارم بأصغر قطعي (`<`) التي تمنع تداخل اليوم الواحد (`max_train_time + label_horizon + embargo < min_val_time`).
- مقارنة خمس استراتيجيات حقيقية على بيانات زمنية متعددة الكيانات (`1,200` حدث عبر `120` عميلاً على مدار `180` يوماً مع انزياح زمني): `StratifiedKFold`، و`GroupKFold`، و`StratifiedGroupKFold`، و`TimeSeriesSplit`، ومقسّم مخصص متوافق مع `scikit-learn` باسم `PurgedEmbargoedTimeSeriesSplit`.
- إثبات تسرّب المعالجة المسبقة كمياً عبر مقارنة التجهيز قبل التقسيم (`StandardScaler` و`SelectKBest` على `X_all`) ضد خط `Pipeline` النظيف داخل طيات التحقق المتقاطع.
- اجتياز جميع اختبارات [`tests/test_splits_leakage_checkpoint.py`](tests/test_splits_leakage_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| بنية البيانات | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **سجلات متكررة لنفس العميل أو المريض أو المتجر (دون تسلسل زمني حرج)** | **`StratifiedGroupKFold`** لضمان صفر تداخل للكيانات مع الحفاظ على توازن الفئات | استخدم `GroupKFold` في مسائل الانحدار المستمر حيث لا توجد فئات طبقية | استخدام `StratifiedKFold` العادي الذي يحفظ بصمة الكيان ويضخّم `ROC-AUC` زيفاً |
| **أحداث ومعاملات زمنية بأفق تسمية متعدد الأيام (`Label Horizon > 0`)** | **`PurgedEmbargoedTimeSeriesSplit`** (تطهير أفق التسمية + فاصل حظر صارم `<`) | يكفي `TimeSeriesSplit` فقط إذا كانت التسمية فوريةً ($H = 0$) وكل طية تفصلها طوابع زمنية فريدة دون تداخل يومي | استخدام شرط `max_train <= min_val` الضعيف الذي يسرّب أحداث اليوم الحدودي نفسه |
| **المعالجة المسبقة واختيار الخصائص داخل `CV`** | **تغليف كل محوّل داخل `sklearn.pipeline.Pipeline`** قبل استدعاء `cross_val_score` | في النماذج الموزعة الضخمة، احفظ إحصاءات كل طية بشكل مستقل مع التحقق الآلي من مصدرها | استدعاء `.fit_transform(X_all)` على كامل البيانات قبل التقسيم أو التحقق المتقاطع |

> **متى لا تستخدم التقسيم العشوائي أو `TimeSeriesSplit` الخام؟**
> لا تستخدم التقسيم العشوائي (`train_test_split` أو `StratifiedKFold`) أبداً عندما تظهر نفس الهوية (عميل، جهاز، مستند، مريض) في أكثر من صف، ولا تستخدم `TimeSeriesSplit` الخام عندما توجد عدة أحداث في اليوم الواحد أو عندما تتأخر معرفة النتيجة عدة أيام (`label_horizon_days > 0`)؛ لأن التقييم سيقيس قدرتك على حفظ الماضي القريب وتسرّب المعلومات المستقبلية بدلاً من التعميم الحقيقي.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["بيانات زمنية متعددة الكيانات (1200 حدث / 120 عميلاً)"] --> SPLIT["1. تقسيم صارم أولاً"]
    SPLIT --> SGKF["StratifiedGroupKFold (عزل الكيانات + توازن الفئات)"]
    SPLIT --> PETS["PurgedEmbargoedTimeSeriesSplit (تطهير H + حظر Delta)"]
    SGKF --> PIPE["2. sklearn Pipeline: fit على Train فقط ثم transform على Val"]
    PETS --> PIPE
    PIPE --> AUDIT["3. مدقق assert_strict_split_invariants"]
```

### 1. قاعدة عزل الكيانات (`Group Disjointness`)

لضمان قياس التعميم على عملاء لم يرهم النموذج قط، يجب أن يكون تقاطع مجموعات المعرّفات خالياً تماماً في كل طية:

$$G_{\text{train}} \cap G_{\text{val}} = \varnothing, \qquad G_{\text{train}} \cap G_{\text{test}} = \varnothing$$

حيث يمثل $G_S = \{g_i : i \in S\}$ مجموعة الكيانات الفريدة في الشريحة $S$.

### 2. متراجحة الترتيب الزمني الصارم والتطهير وفجوة الحظر (`Purge + Strict Embargo`)

إذا كان لكل حدث في التدريب زمن وقوع $t_i$ وأفق تسمية قدره $H$ يوماً (أي لا تتأكد النتيجة الحقيقية إلا عند $t_i + H$)، ونرغب في فاصل أمان إضافي (`Embargo`) قدره $\Delta_{\text{embargo}} \ge 0$ لمنع الارتباط الذاتي القصير، فيجب فرض المتراجحة **القطعية** التالية (بإشارة `<` الصارمة لإغلاق ثغرة التداخل في اليوم نفسه):

$$t_{\text{train}}^{\max} + H + \Delta_{\text{embargo}} < t_{\text{val}}^{\min}$$

حيث $t_{\text{train}}^{\max} = \max_{i \in \text{train}} t_i$ و$t_{\text{val}}^{\min} = \min_{j \in \text{val}} t_j$. أي صف تدريبي يقع ضمن نافذة التطهير والحظر $[t_{\text{val}}^{\min} - H - \Delta_{\text{embargo}},\, t_{\text{val}}^{\min})$ يُستبعد تلقائياً من تلك الطية حتى لا تتسرّب أي معلومة مستقبلية إلى التدريب.

---

## 3. أعطال التقسيم وتسرّب البيانات الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. حفظ بصمة الكيان (`Entity Memorization`)** | هبوط حاد في `ROC-AUC` (`-0.18` إلى `-0.20`) عند دخول عملاء جدد | استخدام `StratifiedKFold` على سجلات متعددة للعميل نفسه | الانتقال إلى `StratifiedGroupKFold` والتحقق من `shared_entities == 0` |
| **2. تداخل اليوم الحدودي (`Same-Timestamp Overlap`)** | تسرّب صامت بين آخر يوم في التدريب وأول يوم في التحقق | فحص `max_train > min_val` الضعيف أو تقسيم فهرس الصفوف في `TimeSeriesSplit` الخام | فرض شرط أصغر قطعي `<` على الطوابع الزمنية الفريدة (`t_train_max < t_val_min`) |
| **3. تسرّب أفق التسمية (`Multi-Day Label Overlap`)** | تقييم متفائل زائفاً لأن تسميات نهاية التدريب تعتمد على أحداث داخل فترة التحقق | تجاهل طول أفق التسمية `label_horizon_days` عند قص شريحة التدريب | تطبيق نافذة التطهير `Purge` مع فاصل حظر `Embargo` عبر `PurgedEmbargoedTimeSeriesSplit` |
| **4. اختيار الخصائص أو التطبيع قبل التقسيم** | يقفز `ROC-AUC` على بيانات ضجيج عشوائي خالص من `0.50` إلى `0.78+` | استدعاء `StandardScaler().fit(X_all)` و`SelectKBest().fit(X_all, y)` قبل `CV` | وضع جميع خطوات المعالجة واختيار الخصائص داخل `Pipeline` واحد يُدرَّب داخل كل طية |
| **5. اختلال توزيع الفئة بين طيات `GroupKFold`** | تذبذب كبير في نتائج التحقق المتقاطع خاصةً مع الفئات النادرة | `GroupKFold` يعزل الكيانات دون موازنة نسبة الفئة الإيجابية | اعتماد `StratifiedGroupKFold` لتوحيد عزل الكيانات وتوازن الفئات معاً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **الرسم التشخيصي المدمج (`image/png`)** الذي يعرض الجدول الزمني لطيات `PurgedEmbargoedTimeSeriesSplit` (`Train` و`Purge` و`Embargo` و`Validation`) وفجوة التضخيم الكمي بين المقسّمات وتسرّب المعالجة المسبقة، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/leakage_safe_splitter.py --out /tmp/sdc_t02_s02.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_splits_leakage_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [scikit-learn — Cross-validation & Splitting Guide](https://scikit-learn.org/stable/modules/cross_validation.html) — الدليل الرسمي لاختيار مقسّمات البيانات الطبقية والمجمّعة والزمنية.
- [scikit-learn — Common Pitfalls & Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html) — حالات موثقة لتسرّب المعالجة المسبقة وكيفية إغلاقها عبر `Pipeline`.
- [scikit-learn — StratifiedGroupKFold Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) — المرجع الدقيق لعزل الكيانات مع الحفاظ على نسب الفئات.
- [scikit-learn — TimeSeriesSplit Official Reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — أساسيات التقسيم الزمني المتقدم وحدود استخدامه مع فجوة `gap`.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Cross Validation Fundamentals](https://www.youtube.com/watch?v=fSytzGwwBVw) *(EN — شرح منهجي لأساسيات التحقق المتقاطع ومنع تلوث بيانات الاختبار)*.
- [StatQuest — Machine Learning (قائمة تشغيل شاملة)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN — مرجع بصري متكامل لتقييم النماذج والتحقق الإحصائي وتفادي فرط التخصيص)*.

---

[المحطة السابقة: صياغة المشكلة وسير عمل تعلّم الآلة](../01-problem-framing-and-ml-workflow/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المعالجة المسبقة وهندسة الخصائص](../03-preprocessing-and-feature-engineering/README.md)
