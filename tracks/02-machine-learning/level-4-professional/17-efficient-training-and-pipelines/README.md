[المحطة السابقة: مشروع المستوى المتقدم](../../level-3-advanced/project-forecasting-or-recommendation-benchmark/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md)

---

# المحطة 17 — `Efficient training and pipelines` | التدريب الفعّال وخطوط المعالجة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/17-efficient-training-and-pipelines/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` قوانين التسريع وأمدال وحتمية الأثر وبوابات تكافؤ `ONNX` + `50 د` مختبر معالجة `60,000` صف كسولاً عبر `Polars LazyFrame` مقابل `pandas` وتصدير `scikit-learn Pipeline` إلى `ONNX Runtime` وتسجيل الأثر المعزول في `MLflow 3.x SQLite` + `35 د` تحدي المتعلّم `# TODO` لبناء تدقيق `ONNX` وفحص الصف الفارغ وحجم الدفعة + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتقدم — مشروع معياري للتنبؤ أو التوصية](../../level-3-advanced/project-forecasting-or-recommendation-benchmark/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/modular_ml_pipeline.py`](examples/modular_ml_pipeline.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_efficient_pipelines_checkpoint.py`](tests/test_efficient_pipelines_checkpoint.py) |

> **ربط معماري مع تتبّع التجارب الإنتاجي:** تدمج هذه المحطة **قابلية التكرار الموضعية (`Offline Provenance`)** — تثبيت البذرة وبصمة البيانات المتدفقة `SHA-256` وبصمة `uv.lock` وتسجيل تشغيل معزول في `MLflow 3.x SQLite` وتوقيع النموذج (`Model Signature`) — مباشرةً داخل خط المعالجة الفعّال. أما تشغيل خوادم تتبع مركزية وسجل النماذج المؤسسي وربطها بخطوط `CI/CD` فتفصّله المحطة المخصصة في مسار `MLOps`: [المسار 08 / المحطة 06 — تتبّع التجارب وسجل النماذج (`Experiment Tracking`)](../../../08-mlops-deployment/level-2-intermediate/06-experiment-tracking/README.md).

---

## 1. المشكلة الهندسية والقرار المعماري

تنهار كثير من خطوط تعلّم الآلة عند الانتقال إلى الإنتاج بسبب ثلاث فجوات مترابطة: (1) **اختناق إعداد الميزات** عند تجميع عشرات الآلاف من المعاملات المتكررة عبر `pandas` المتسلسل في الذاكرة، (2) **انحراف التدريب عن الخدمة (`Train/Serving Skew`)** وأعطال الأعمدة الفارغة كلياً (`All-Null Columns`) حين يُفصل كود التحضير عن النموذج أو يُعاد كتابته يدوياً في خدمة الاستدلال، و(3) **فقدان الأثر الحتمي (`Missing Provenance`)** حين يختفي ارتباط ملف النموذج `.onnx` ببصمة البيانات `SHA-256` وتوقيع المدخلات (`Model Signature`) وإصدار الحزم (`uv.lock`).

تبني هذه المحطة خط تدريب وخدمة إنتاجياً متكاملاً على `CPU` يجمع أربع ركائز فعلية:
- **هندسة ميزات كسولة فائقة السرعة عبر `Polars` (`pl.LazyFrame`):** معالجة `60,000` صف معاملات (`2,500` حساب × `24` حركة) بتصفية كسولة ودوال نوافذ مجمّعة (`over("account_id")`) وتجميع نهائي، مع مقارنة مباشرة ضد `pandas` الفوري (`Eager`) والتحقق من التطابق العددي (`feature_parity_max_diff < 1e-6`).
- **خط `scikit-learn` معياري محصّن ضد الأعمدة الفارغة كلياً + مقارنة `LightGBM`:** تغليف `ColumnTransformer` مع `SimpleImputer(..., keep_empty_features=True)` و`StandardScaler` و`LogisticRegression` لمعالجة العمود الفارغ كلياً (`all_null_legacy_score`) وصفوف الاستدلال الفارغة تماماً (`All-NaN Row`) دون أي استثناء `StatisticsError`، جنباً إلى جنب مع مرجع `LGBMClassifier(n_jobs=1, verbose=-1)`.
- **تصدير `ONNX` والتحقق من انعدام الانحراف وتدرّج الدفعات:** تحويل خط `scikit-learn` كاملاً (المعالجة + المصنّف) إلى صيغة `.onnx` عبر `skl2onnx`، ثم التحقق من **تطابق الاستدلال داخل `onnxruntime.InferenceSession` بدقة `< 1e-5`** وقياس تسارع الإنتاجية (`rows/sec`) وزمن الاستجابة (`p50 / p95 ms`) بين الاستدلال المفرد (`batch_size = 1`) والدفعات المتجهة (`16` -> `64` -> `256` -> `1024`).
- **حوكمة الأثر الموضعي (`Offline Provenance` عبر `MLflow 3.x SQLite`):** حساب بصمة `SHA-256` المتدفقة للبيانات و`uv.lock` وملف `.onnx` وتسجيل التشغيل والتوقيع والمخرجات داخل قاعدة `SQLite` معزولة كلياً في مجلد مؤقت (`tempfile.TemporaryDirectory()` / `tmp_path`) دون تلويث جذر المستودع بأي ملفات `mlruns/` أو `mlflow.db`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **هندسة الميزات الجدولية** | **`Polars` بالوضع الكسول (`pl.LazyFrame`) مع دمج المخططات والمرشحات قبل `.collect()`** | استخدم `DuckDB` للاستعلامات التحليلية متعددة الجداول على `Parquet/S3` أو `pandas` للجداول الصغيرة جداً (`< 5,000` صف) | كتابة حلقات `df.iterrows()` أو `groupby.apply` في `pandas` على عشرات الآلاف من الصفوف |
| **حماية `Train/Serving Skew`** | **تغليف `ColumnTransformer + SimpleImputer(keep_empty_features=True)` وتصدير كامل خط `Pipeline` إلى `.onnx`** | استخدم `joblib`/`skops` فقط إذا كانت بيئة الخدمة هي نفسها `Python` وبنفس إصدار `scikit-learn` تماماً | حفظ أوزان المصنّف وحده وإعادة كتابة منطق التعويض والتقييس يدوياً داخل `API` |
| **تسريع الاستدلال على `CPU`** | **`onnxruntime.InferenceSession` مع تجميع دفعات ديناميكي (`Dynamic Micro-Batching`)** | استخدم `batch_size = 1` فقط لخدمات زمن الاستجابة الفوري جداً (`< 5 ms` بدون انتظار تجميع) | تشغيل `predict_proba` صفاً بصف داخل حلقة `Python` عند تسجيل دفعات ليلية أو طلبات متزامنة |
| **قابلية التكرار الموضعية** | **بصمة `SHA-256` متدفقة + `uv.lock` + `MLflow 3.x SQLite` معزول + `infer_signature`** | اربط خادم `MLflow` مركزي في مسار `08/06-experiment-tracking` عند العمل ضمن فريق متعدد المهندسين | ترك مجلدات `mlruns/` أو قواعد `mlflow.db` عشوائية داخل المستودع أو تجاهل توثيق بصمة البيانات |

> **متى لا تحتاج `Polars` أو `ONNX`؟**
> لا تستبدل `pandas` بمكتبة `Polars` إذا كان حجم البيانات صغيراً جداً (`< 5,000` صف) ويُنفّذ مرة واحدة أثناء استكشاف سريع؛ لأن زمن التحويل بين الإطارات قد يمحو فرق الميلي ثانية. وبالمثل **لا تحتاج `ONNX Runtime`** إذا كان النموذج يعمل مرة واحدة أسبوعياً في مهمة دفعات بطيئة ليست محدودة بزمن استجابة، أو إذا كان نموذجك يعتمد على تحويلات مخصصة غير مدعومة في `skl2onnx` وتخدمه داخل نفس حاوية `Python` المقيدة بالإصدار؛ فالبساطة التشغيلية تتفوق عندما لا يوجد اختناق أداء أو تعدد لغات خدمة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["60,000 صف معاملات + عمود فارغ كلياً"] --> PL["Polars LazyFrame (Filter + Over Window + GroupBy)"]
    RAW --> PD["pandas Eager Benchmark (Parity < 1e-6)"]
    PL --> PIPE["sklearn ColumnTransformer + SimpleImputer(keep_empty_features=True) + LogReg"]
    PIPE --> ONNX["skl2onnx Export -> onnxruntime.InferenceSession"]
    ONNX --> GATE["Zero-Skew Gate (< 1e-5) + Batch Throughput Scaling"]
    ONNX --> MLF["Isolated SQLite MLflow 3.x (SHA-256 + Signature + .onnx Artifact)"]
```

### 1. قانون أمدال وحد التسريع (`Amdahl's Law & Speedup`)

عند تسريع جزء قابل للتوازي أو التحسين المتجه بنسبة $p \in [0, 1]$ بمقدار تسريع $s$ (مثل الانتقال من تجميع `pandas` إلى `Polars LazyFrame` أو تفعيل الاستدلال بالدفعات في `ONNX Runtime`)، يكون التسريع الكلي الأقصى محكوماً بالجزء المتسلسل $(1 - p)$:

$$S_{\text{overall}}(s) = \frac{1}{(1 - p) + \frac{p}{s}}, \qquad \lim_{s \to \infty} S_{\text{overall}}(s) = \frac{1}{1 - p}$$

### 2. الإنتاجية مقابل زمن الاستجابة في الدفعات (`Batch Throughput vs. Latency`)

عند معالجة دفعة حجمها $B$ بزمن ثابت لنداء الاستدلال $t_0$ (تكلفة عبور `Python -> C++` وتهيئة الجلسة) وزمن حوسبة لكل صف $t_{\text{row}}$:

$$L(B) = t_0 + B \cdot t_{\text{row}}, \qquad \text{Throughput}(B) = \frac{B}{L(B)} = \frac{1}{\frac{t_0}{B} + t_{\text{row}}}$$

كلما كبر حجم الدفعة $B$ تلاشت كلفة النداء الثابتة $t_0 / B$ فقفزت الإنتاجية (`rows/sec`) عشرات الأضعاف بينما يظل زمن استجابة الدفعة الواحدة $L(B)$ تحت المراقبة عبر `p95`.

### 3. بوابة انعدام الانحراف بين التدريب والخدمة (`Max-Abs Parity Bound`)

للتحقق من تكافؤ مخرجات `scikit-learn` مع نموذج `.onnx` داخل `onnxruntime` عبر كامل مجموعة الاختبار وصفوف الحالات الحدية (بما فيها صف مفقود بالكامل `x_nan`):

$$\Delta_{\max} = \max_{x \in \mathcal{X}_{\text{test}} \cup \{x_{\text{nan}}\}} \left| \hat{p}_{\text{sklearn}}(x) - \hat{p}_{\text{ONNX}}(x) \right| < 10^{-5}$$

---

## 3. أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار خط المعالجة أمام عمود فارغ كلياً** | خطأ `StatisticsError` أو تغير مفاجئ في عدد الأعمدة بعد `SimpleImputer` | حذف الأعمدة الفارغة تلقائياً عند غياب `keep_empty_features=True` | تفعيل `SimpleImputer(..., keep_empty_features=True)` وتضمين اختبار صف فارغ `All-NaN` |
| **2. تسرّب ملفات `mlruns/` و`mlflow.db` إلى المستودع** | تلويث `git status` وتضخم حجم المستودع وتعارض مسارات الاختبارات | استدعاء `mlflow.start_run()` دون تحديد `tracking_uri` معزول | استخدام `MlflowClient(tracking_uri=f"sqlite:///{tmp}/mlflow.db")` مع `artifact_location` داخل مجلد مؤقت |
| **3. انحراف عددي صامت بعد تصدير `ONNX`** | اختلاف قرارات الإنتاج عن التدريب عند القيم الحدية | تصدير نموذج ذي تقريب مختلف دون فحص `max_abs_diff` أو نسيان `zipmap=False` | فرض بوابة تحقق آلية `max_abs_diff < 1e-5` مع `options={id(pipe): {"zipmap": False}}` |
| **4. استنزاف المعالج في الاستدلال صفاً بصف** | انخفاض الإنتاجية إلى بضعة آلاف صف/ثانية رغم صغر النموذج | هيمنة تكلفة الاستدعاء الثابتة $t_0$ عند `batch_size = 1` | استخدام الاستدلال بالدفعات المتجهة (`64–1024`) وقياس منحنى `rows/sec` مقابل `p95` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** (سرعة `Polars` مقابل `pandas`، تدرّج دفعات `ONNX Runtime`، وتوزيع فجوة الانحراف الصفرية)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/modular_ml_pipeline.py --out /tmp/sdc_t02_s17.png
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_efficient_pipelines_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [Polars User Guide — Lazy API & Query Optimization](https://docs.pola.rs/user-guide/lazy/) — الدليل الرسمي للمعالجة الكسولة وتحسين خطط الاستعلام في `Polars`.
- [sklearn-onnx (`skl2onnx`) Official Documentation](https://onnx.ai/sklearn-onnx/) — تحويل خطوط `scikit-learn` (`ColumnTransformer` و`Pipeline`) إلى صيغة `ONNX`.
- [ONNX Runtime — Python Inference Guide](https://onnxruntime.ai/docs/get-started/with-python.html) — تشغيل جلسات `InferenceSession` وضبط الأداء على المعالج.
- [scikit-learn — Pipelines and Composite Estimators](https://scikit-learn.org/stable/modules/compose.html) — بناء خطوط معالجة موحدة تمنع انحراف التدريب عن الخدمة.
- [MLflow Official Docs — ML Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/) — توثيق تتبع التجارب وتوقيعات النماذج وحفظ المخرجات القابلة لإعادة التشغيل.

### شروحات فيديو مختارة (YouTube)
- [NeuralNine — Polars Crash Course - Modern Data Frames in Python](https://www.youtube.com/watch?v=OlsRyy-au0E) *(EN — مدخل تطبيقي مباشر لتسريع معالجة البيانات الجدولية عبر `Polars` والوضع الكسول مقارنة بمكتبة `pandas`)*.
- [AI Star Pick — ONNX Runtime: High-Performance Cross-Platform ML Inference Engine](https://www.youtube.com/watch?v=dxYDzroFv6Y) *(EN — شرح معمارية `ONNX Runtime` وتسريع الاستدلال وتوحيد نشر النماذج عبر المنصات)*.

---

[المحطة السابقة: مشروع المستوى المتقدم](../../level-3-advanced/project-forecasting-or-recommendation-benchmark/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حوكمة النماذج والتدقيق](../18-model-governance-and-audit/README.md)
