[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [المحطة السابقة: دراسة حالة شاملة لتعلّم الآلة](../20-end-to-end-ml-case-study/README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع التخرج (المستوى المحترف) — `Reproducible model validation package` | حزمة تحقق قابلة للتكرار للنماذج

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`02-machine-learning`) — مشروع التخرج الختامي (`Level 4 Graduation Capstone`) |
| **الوقت الواقعي** | **1080 دقيقة (`18 ساعة`)** (`240 د` تصميم وهندسة الحزمة القابلة للتثبيت `starter/pyproject.toml` مع `PEP 735` ونقطة الدخول الطرفية `sdc-validate-model` + `240 د` بوابة سلامة البيانات المتدفقة `SHA-256` ومخطط `Polars` + `240 د` تصدير `skl2onnx` والتحقق من تكافؤ `onnxruntime` الصارم `< 1e-5` وحقن الفساد + `210 د` بوابات المعايرة `ECE/Brier` والعدالة `Fairlearn` والانحراف `10-Quantile PSI + KS` والتوقيع التشفيري `HMAC-SHA256` + `150 د` اختبارات السيناريوهات الخمسة وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` قابلة للتثبيت عبر `starter/pyproject.toml` مع واجهة طرفية حتمية `0 / 1`) |
| **المتطلبات السابقة** | إكمال محطات المستوى المحترف (`17`، `18`، `20`) |
| **الحزم الفعلية** | `polars`، `numpy`، `pandas`، `scipy`، `scikit-learn`، `lightgbm`، `skl2onnx`، `onnxruntime`، `fairlearn`، `pydantic` |
| **الشهادة المقترحة** | [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/model_validation_pkg/`](starter/model_validation_pkg/__init__.py) · [`starter/model_validation_pkg/cli.py`](starter/model_validation_pkg/cli.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق مشروع التخرج

يمثّل هذا المشروع التتويج النهائي لمسار **تعلّم الآلة (`02-machine-learning`)**: تحويل جميع معايير النضج الإنتاجي التي تعلّمتها عبر المسار إلى **حزمة `Python` حقيقية قابلة للتثبيت (`model_validation_pkg`)** تعمل كبوابة إطلاق آلية في خطوط `CI/CD` برموز خروج حتمية (`0` للترقية `PROMOTE` و`1` للحجب `BLOCKED`) وتُصدر تقرير `JSON` موقّعاً تشفيرياً عبر **`SHA-256 + HMAC-SHA256`**.

تُنظَّم الحزمة في أربع وحدات متماسكة داخل [`starter/model_validation_pkg/`](starter/model_validation_pkg/__init__.py):

1. **بوابة سلامة البيانات والمخطط (`integrity.py`):** حساب بصمة **`SHA-256` متدفقة عبر كامل بايتات وصفوف الملف** (`compute_streaming_sha256` على مقاطع ثابتة دون تحميل الملف كاملاً في الذاكرة) لإثبات أن أي تلاعب ولو في **الصف الأخير فقط** يغيّر البصمة فوراً، متبوعاً بفحص المخطط وأنواع الأعمدة ونسب القيم المفقودة عبر **`Polars`**.
2. **بوابة تصدير وتكافؤ `ONNX` (`onnx_parity.py`):** تدريب خط `scikit-learn` (`ColumnTransformer + SimpleImputer(keep_empty_features=True) + StandardScaler + LogisticRegression`) ومقارنة `LightGBM` (`n_jobs=1, verbose=-1`)، ثم تصدير الخط إلى `.onnx` عبر **`skl2onnx`** والتحقق من انعدام انحراف التدريب عن الخدمة داخل **`onnxruntime.InferenceSession`** (`max_abs_diff < 1e-5`، بما يشمل صفاً فارغاً بالكامل `All-NaN`) مع دعم اختبار حقن ملف `ONNX` معطوب (`build_corrupted_onnx_artifact`).
3. **بوابات المعايرة والعدالة والانحراف والتوقيع (`gates.py`):**
   - **بوابة المعايرة (`CalibrationGateResult`):** فحص خطأ المعايرة المتوقع **`ECE`** و**`Brier Score`**.
   - **بوابة العدالة (`FairnessGateResult`):** تدقيق شرائح المجموعات عبر **`fairlearn.metrics.MetricFrame`** وفجوتي **`EOD`** و**`DPD`**.
   - **بوابة الانحراف (`DriftGateResult`):** حساب **`10-Quantile PSI`** واختبار **`scipy.stats.ks_2samp`** المقاوم للتكرارات عبر جميع الميزات العددية.
   - **تقرير `Pydantic v2` الموقّع (`SignedValidationReport`):** تجزئة جسم التقرير المعياري عبر `SHA-256` وتوقيعه عبر `HMAC-SHA256` مع دالة تحقق ثابتة الزمن (`verify_report_signature`).
4. **الواجهة الطرفية الحتمية (`cli.py` — `sdc-validate-model`):** تشغيل الحزمة على السيناريوهات الخمسة (`clean` و`tampered-tail` و`onnx-skew` و`fairness-violation` و`drift-breach`) وإرجاع رمز الخروج `0` أو `1` مع سرد دقيق لكل بوابة فاشلة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **التحقق من سلامة البيانات** | **تجزئة متدفقة كاملة `SHA-256` لكل الملف + فحص المخطط عبر `Polars`** | أضف `Parquet Row-Group Checksums` أو `Iceberg Snapshot ID` في مستودعات بيتابايت | أخذ بصمة أول `5` صفوف فقط (يفشل تماماً أمام تلاعب الذيل) |
| **تغليف بوابة الإصدار** | **حزمة `pyproject.toml` (`PEP 735`) بنقطة دخول `CLI` تعيد رموز `0 / 1`** | لفّ الأداة داخل صورة حاوية ثابتة (`OCI Container`) لتشغيلها داخل أي منصة `CI` | الاعتماد على سكربت دفتر تفاعلي يدوي لا يمكن ربطه ببوابة دمج آلية |
| **منع انحراف التدريب والخدمة** | **تصدير كامل `Pipeline` إلى `.onnx` وفحص `onnxruntime` بدقة `< 1e-5`** | استخدم `skops` داخل نفس بيئة `Python` فقط عند استحالة تحويل خطوة مخصصة إلى `ONNX` | افتراض تطابق ملف `.onnx` بعد التصدير دون بوابة مقارنة عددية آلية |
| **سلامة تقرير التدقيق** | **`Pydantic v2 (extra="forbid")` + بصمة `SHA-256` وتوقيع `HMAC-SHA256`** | استعمل مفاتيح غير متماثلة (`Sigstore / Cosign`) عندما يحتاج مراجع خارجي للتحقق دون مفتاح مشترك | حفظ تقرير `JSON` غير موقّع قابل للتعديل اليدوي قبل إرساله لمجلس الاعتماد |

> **متى لا تحتاج توقيعاً تشفيرياً وحزمة `ONNX` مستقلة؟**
> أثناء الاستكشاف الأولي للنموذج (`Proof-of-Concept`) داخل بيئة بحثية مغلقة لا تُصدر قرارات إنتاجية، يكفي تشغيل اختبارات تقسيم البيانات والقياس الأساسي دون تعقيد التصدير إلى `ONNX` وتوقيع التقارير. أما بمجرد دخول النموذج مسار إطلاق إنتاجي متكرر في `CI/CD` فإن هذه البوابات الخمس تتحول إلى خط الدفاع الأول ضد التلاعب والانحراف والانحياز.

---

## 2. المعمارية والمعادلات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DS["Parquet / CSV Dataset"] --> G1["1. integrity.py<br/>Streaming SHA-256 (All Bytes)<br/>+ Polars Schema & Nulls"]
    G1 --> G2["2. onnx_parity.py<br/>sklearn + LightGBM -> skl2onnx<br/>onnxruntime Parity (< 1e-5)"]
    G2 --> G3["3. gates.py<br/>ECE & Brier + Fairlearn EOD/DPD<br/>+ 10-Quantile PSI & KS"]
    G3 --> SIGN["SHA-256 + HMAC-SHA256<br/>SignedValidationReport (Pydantic v2)"]
    SIGN --> CLI{"4. cli.py (sdc-validate-model)<br/>Exit 0: PROMOTE | Exit 1: BLOCKED"}
```

### المعادلات الحاكمة لبوابات الحزمة

1. **التكافؤ العددي بين التدريب وخدمة `ONNX Runtime`:**

$$\Delta_{\text{ONNX}} = \max_{x \in \mathcal{X}_{\text{eval}} \cup \{x_{\text{NaN}}\}} \left| \hat{p}_{\text{sklearn}}(x) - \hat{p}_{\text{ORT}}(x) \right| < 10^{-5}$$

2. **خطأ المعايرة المتوقع (`ECE`) ومؤشر `10-Quantile PSI` وفجوة `EOD`:**

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\left|\text{acc}(B_m) - \text{conf}(B_m)\right|, \qquad \text{PSI} = \sum_{k=1}^{K} (A_k - E_k)\ln\!\left(\frac{\max(A_k,\varepsilon)}{\max(E_k,\varepsilon)}\right)$$

3. **التوقيع التشفيري الثابت الزمن لتقرير الإصدار (`HMAC-SHA256`):**

$$\sigma(K, P) = \text{HMAC-SHA256}\!\left(K,\; \text{CanonicalJSON}(P)\right)$$

---

## 3. السيناريوهات الخمسة المثبتة آلياً ودليل التشخيص السريع

| السيناريو الاختباري (`--scenario`) | البوابة المستهدفة | السلوك المثبت آلياً في `pytest` | رمز الخروج (`CI`) |
| :--- | :--- | :--- | :---: |
| **`clean`** | جميع البوابات الخمس + التوقيع | اجتياز `SHA-256` و`Polars` و`ONNX < 1e-5` و`ECE/Brier` و`EOD/DPD` و`PSI/KS` وتحقّق توقيع `HMAC-SHA256` | **`0`** |
| **`tampered-tail`** | `integrity_sha256_schema` | تعديل **الصف الأخير فقط** في ملف `Parquet` يغيّر البصمة المتدفقة ويرفض الإطلاق فوراً | **`1`** |
| **`onnx-skew`** | `onnx_parity` | حقن ملف `.onnx` معطوب داخل `onnxruntime` يكشف انحرافاً يفوق `1e-5` ويحجب النشر | **`1`** |
| **`fairness-violation`** | `fairness_eod_dpd` | حقن تفاوت شرائحي يرفع `EOD` و`DPD` فوق العتبة المسموحة في `Fairlearn MetricFrame` | **`1`** |
| **`drift-breach`** | `drift_psi_ks` | توزيع اختبار منزاح يرفع `10-Quantile PSI >= 0.25` مع `ks_pvalue < 0.01` ويوقف الترقية | **`1`** |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة قابلة للتثبيت والتطوير الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وهيكلة الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة (`PEP 735`) ونقطة الدخول الطرفية `sdc-validate-model`.
- [`starter/model_validation_pkg/integrity.py`](starter/model_validation_pkg/integrity.py) — البصمة المتدفقة `SHA-256` وفحص `Polars`.
- [`starter/model_validation_pkg/onnx_parity.py`](starter/model_validation_pkg/onnx_parity.py) — التدريب وتصدير `skl2onnx` وتكافؤ `onnxruntime`.
- [`starter/model_validation_pkg/gates.py`](starter/model_validation_pkg/gates.py) — بوابات `ECE / Brier` و`Fairlearn` و`PSI / KS` والتوقيع `HMAC-SHA256`.
- [`starter/model_validation_pkg/cli.py`](starter/model_validation_pkg/cli.py) — واجهة الطرفية الحتمية `0 / 1`.

```bash
# 1. تشغيل السيناريو النظيف وإصدار تقرير JSON موقّع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=starter python3 -m model_validation_pkg.cli --scenario clean --json

# 2. اختبار حجب أي سيناريو فشل (مثال: تلاعب الصف الأخير أو انحراف ONNX)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=starter python3 -m model_validation_pkg.cli --scenario tampered-tail

# 3. تشغيل حزمة اختبارات القبول الكاملة (5 سيناريوهات + فحص pyproject.toml)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **التجزئة المتدفقة `SHA-256` وفحص مخطط `Polars`** | 20% | كشف تلاعب الذيل في الصف الأخير والتحقق الكامل من الأعمدة والأنواع والقيم المفقودة |
| **تصدير `skl2onnx` وتكافؤ `onnxruntime` الصارم** | 25% | `max_abs_diff < 1e-5` على الاختبار والصف الفارغ، وحجب ملف `ONNX` المعطوب |
| **بوابات `ECE/Brier` و`Fairlearn` و`10-Quantile PSI + KS`** | 25% | قبول الحالة النظيفة وحجب انتهاك العدالة أو الانحراف التوزيعي حتمياً |
| **التغليف `pyproject.toml` والتوقيع التشفيري و`pytest`** | 30% | تحقق توقيع `HMAC-SHA256`، ورموز خروج `CLI` (`0 / 1`)، واجتياز `tests/test_capstone.py` بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) — الشهادة الاحترافية المقترحة بعد التخرج من مسار تعلّم الآلة؛ تغطي تصميم وهندسة وبناء وأتمتة ومراقبة أنظمة تعلّم الآلة الإنتاجية على نطاق واسع.
- [Polars User Guide — Lazy API & Query Optimization](https://docs.pola.rs/user-guide/lazy/) — التوثيق الرسمي لفحص البيانات الجدولية ومعالجتها عالية الكفاءة عبر `Polars`.
- [sklearn-onnx (`skl2onnx`) Official Documentation](https://onnx.ai/sklearn-onnx/) — تحويل خطوط `scikit-learn` إلى صيغة `ONNX` الإنتاجية.
- [ONNX Runtime — Python Inference Guide](https://onnxruntime.ai/docs/get-started/with-python.html) — تشغيل جلسات `InferenceSession` وضمان تطابق الاستدلال الإنتاجي.
- [Fairlearn — Assessment & MetricFrame User Guide](https://fairlearn.org/main/user_guide/assessment/index.html) — تدقيق فجوات العدالة الشرائحية (`EOD` و`DPD`) آلياً.
- [SciPy Reference — `scipy.stats.ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) — اختبار كولموغوروف–سميرنوف ثنائي العينات لكشف انحراف التوزيع.
- [Pydantic v2 — Official Documentation](https://docs.pydantic.dev/latest/) — التحقق الصارم من عقود التقارير والسياسات عبر `ConfigDict(extra="forbid")`.

---

## 7. الخطوة التالية وقائمة التخرج من المسار (`Portfolio`)

تهانينا بإتمام جميع محطات ومشاريع **مسار تعلّم الآلة (`02-machine-learning`)**! قبل الانتقال للمسار التالي:
- [ ] اجتياز جميع السيناريوهات الخمسة في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] نشر حزمة `model_validation_pkg` على GitHub مع تقرير `JSON` موقّع عبر `HMAC-SHA256` وملف `CI` يطبّق `sdc-validate-model`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومراجعة [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md).
- لمتابعة التعمق التخصصي في الخريطة: [**المسار 03 — التعلّم العميق (`Deep Learning`)**](../../../03-deep-learning/README.md) أو [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md).

[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md)
