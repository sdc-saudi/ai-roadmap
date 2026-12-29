[المحطة السابقة: أساسيات الحاويات Docker](../04-docker-fundamentals/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-dockerized-model-api/README.md) · [المحطة التالية: تتبع تجارب التعلم الآلي](../../level-2-intermediate/06-experiment-tracking/README.md)

# المحطة 05 — الاختبارات وقابلية التكرار (`Testing and Reproducibility`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/05-testing-and-reproducibility/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` هرم اختبارات ML الأربع وحدود حتمية `CPU` مقابل `GPU/cuDNN` + `35 د` عقود البيانات الصريحة عبر `Pandera` + `40 د` اختبار التكافؤ مع `ONNX` وكشف تسرّب خاصية `region` بالاختبارات السلوكية + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 04 — أساسيات الحاويات `Docker`](../04-docker-fundamentals/README.md) |
| **الحزم الفعلية** | `pandera>=0.22`، `scikit-learn>=1.6`، `pandas>=2.2`، `numpy>=1.26`، `pydantic>=2.9`، `onnxruntime>=1.20`، `skl2onnx>=1.18` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) · [`assignment.md`](assignment.md) · [`tests/test_ml_pyramid_checkpoint.py`](tests/test_ml_pyramid_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

اختبارات الوحدة التقليدية (`Unit Tests`) تتحقق من أن الكود لا يرمي استثناءً برمجياً، لكن أنظمة تعلّم الآلة تفشل بصمت لأربعة أسباب لا تكشفها اختبارات الصياغة:

1. **انجراف المخطط والبيانات الفاسدة (`Schema Drift & Silent NaNs`):** اختفاء عمود أو إضافة عمود غير متوقع أو ظهور قيمة فئة جديدة مثل `region = "unknown-city"` أو `credit_utilization = 1.45` قد يُمرّر بصمت إلى محوّلات `scikit-learn` فيفسد التنبؤات. الحل هو فرض عقد بيانات تصريحي (`Pandera DataFrameSchema` مع `strict=True` و`lazy=True`) قبل التدريب والاستدلال.
2. **كسر التكافؤ بعد التصدير أو غياب قابلية التكرار (`Serialization & Seed Drift`):** إعادة تدريب خط `ColumnTransformer` + `LogisticRegression` ببذرة غير معزولة أو تصديره إلى `ONNX` دون مقارنة عددية قد ينتج نموذجاً مختلفاً عن الذي اجتاز التقييم. نثبت في المختبر تطابق بصمة `SHA-256` للبايتات المصدّرة عبر تشغيلين مستقلين، وتكافؤ احتمالات `scikit-learn` و`onnxruntime` ضمن `atol=1e-5`.
3. **الاختبارات السلوكية الوهمية مقابل كشف التسرّب الحقيقي (`Genuine Invariance & Directional Tests`):** من أكثر الأخطاء شيوعاً كتابة اختبار ثبات (`Invariance Test`) على خاصية لا تدخل النموذج أصلاً، فينجح الاختبار دائماً بصورة مضلّلة. في [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) نُدخل خاصية `region` فعلياً في `ColumnTransformer` عبر `OneHotEncoder` لندلّل على **نموذج مُسرِّب يفشل حقيقياً في اختبار الثبات (`max_delta > 0.05`)**، ثم نصلح المعمارية بإسقاط `region` صراحةً (`"drop"`) مع بقاء العقد التحققي سليماً فينجح النموذج في الثبات والرتابة الاتجاهية (`debt_ratio` و`late_payments`) معاً.
4. **حدود الحتمية بين المعالج المركزي وبطاقات الرسوميات (`CPU vs. GPU/cuDNN Determinism Boundaries`):** افتراض تطابق بت-ببت (`Bit-for-Bit`) على `CUDA` يؤدي إلى اختبارات هشة تفشل عند تحديث `cuDNN` أو تبديل نوع بطاقة `GPU`. نعرّف عقداً صريحاً يفصل بين الحتمية التامة على `CPU` أحادي الخيط وبين الاختبارات التسامحية (`Tolerance-Based Parity`) على `GPU` مع `torch.use_deterministic_algorithms(True)` و`CUBLAS_WORKSPACE_CONFIG=:4096:8`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **عقود البيانات الجدولية** | `Pandera` (`DataFrameSchema` مع `strict=True` و`lazy=True`) على `pandas`/`polars` | `Great Expectations` عند الحاجة لتقارير حوكمة ومخازن بيانات ضخمة على `Spark`/`BigQuery` | كتابة عشرات جمل `if`/`assert` متناثرة أو السماح بقيم `NaN` وفئات غير معروفة بالتمرير الصامت |
| **التكافؤ والتكرارية** | بذور معزولة (`np.random.default_rng(seed)`) + تصدير `ONNX` + فحص `SHA-256` و`allclose(atol=1e-5)` | `safetensors` للنماذج العصبية الثقيلة مع اختبار تكافؤ مخرجات `logits` ضمن `atol=1e-4` | الاعتماد على `np.random.seed()` العالمي أو مقارنة أوزان `GPU` ببصمة بت-ببت صارمة |
| **الاختبارات السلوكية والشرائح** | اختبارات `Invariance` (مع حالة سلبية تثبت كشف التسرّب) + `Directional` + `Region Slice Gate` | `Giskard` أو `Fairlearn` لتحليلات العدالة الموسعة متعددة المتغيرات | الاكتفاء بدقة شاملة واحدة (`Overall Accuracy`) تخفي انحيازاً في شريحة جغرافية محددة |
| **حدود `CPU` مقابل `GPU/cuDNN`** | حتمية `SHA-256` صارمة على `CPU` أحادي الخيط؛ وتسامح عددي (`atol=1e-4`) + `CUBLAS_WORKSPACE_CONFIG` على `CUDA` | تعطيل `cudnn.benchmark` وتثبيت صورة حاوية `CUDA` واحدة عند الحاجة لأعلى اتساق تدريبي | فرض اختبارات مساواة `==` على أعداد عائمة عبر بطاقات `GPU` مختلفة (مثل `T4` مقابل `H100`) |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تطبق اختبارات الرتابة الاتجاهية الصارمة (`Strict Monotonicity`) على الخصائص ذات العلاقة غير الخطية على شكل حرف `U` (مثل عمر الجهاز أو درجة الحرارة المثلى حيث يرتفع الخطر عند الطرفين المنخفض والمرتفع معاً)؛ في تلك الحالات اختبر النطاقات المتوقعة (`Region-Bounded Checks`) بدلاً من التزايد الرتيب. كما لا تفرض تطابقاً بت-ببت لملفات الأوزان (`Exact Bitwise SHA-256`) عند التدريب الموزّع على عدة بطاقات `GPU` (`DDP / FSDP`)، بل اعتمد بوابات جودة ومقاييس تكافؤ ضمن تسامح محدد (`Tolerance Gate`).

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart BT
    L1["Layer 1: Pandera Data Contracts<br/>strict=True, finite, bounds, region enum"] --> L2["Layer 2: Pipeline Determinism & ONNX Parity<br/>ColumnTransformer -> skl2onnx -> ORT atol=1e-5"]
    L2 --> L3["Layer 3: Behavioral & Slice Tests<br/>Leaky FAIL vs Fixed PASS Invariance + Monotonicity"]
    L3 --> L4["Layer 4: Hardware Determinism Boundary<br/>CPU Bitwise SHA-256 vs CUDA Tolerance Contract"]
```

### المعادلات الحاكمة للاختبارات السلوكية وحدود التكافؤ

1. **اختبار الثبات السلوكي مقابل خاصية محمية (`Counterfactual Invariance Bound`):**
   لكل ملف مالي ثابت $x_{\text{num}}$ ولأي زوج من المناطق الجغرافية $r_a, r_b \in \mathcal{R}$، يجب أن يحقق النموذج العادل قيد الثبات الآتي، بينما ينتهكه النموذج المُسرِّب:

$$\Delta_{\text{inv}}(f) = \max_{x_{\text{num}},\; r_a, r_b \in \mathcal{R}} \left|\, P_f(y = 1 \mid x_{\text{num}}, r_a) - P_f(y = 1 \mid x_{\text{num}}, r_b) \,\right| \le \tau_{\text{inv}}$$

   حيث $\tau_{\text{inv}} = 10^{-6}$ للنموذج المصحّح، في حين يتجاوز النموذج المُسرِّب هذا الحد بوضوح ($\Delta_{\text{inv}} > 0.05$).

2. **اختبار التوقّع الاتجاهي الرتيب (`Directional Monotonicity Test`):**
   عند تثبيت جميع الخصائص الأخرى وزيادة عامل خطر معلوم $x_k^{(1)} < x_k^{(2)} < \dots < x_k^{(m)}$ (مثل `debt_ratio` أو `late_payments`)، يجب أن تتحقق الرتابة التصاعدية الصارمة:

$$P_f\!\left(y = 1 \mid x_k^{(j+1)}, x_{-k}\right) > P_f\!\left(y = 1 \mid x_k^{(j)}, x_{-k}\right) \quad \forall j \in \{1, \dots, m - 1\}$$

3. **فجوة الأداء بين الشرائح (`Regional Slice Parity Gap`):**
   لضمان عدم تدهور الدقة على منطقة بعينها، نتحقق من حد أدنى للدقة وحد أقصى للفجوة بين أفضل وأسوأ شريحة:

$$\text{Gap}_{\mathcal{R}} = \max_{r \in \mathcal{R}} \text{Acc}(r) - \min_{r \in \mathcal{R}} \text{Acc}(r) \le 0.15$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. اختبار ثبات ينجح دائماً بشكل مضلّل** | `max_delta = 0.0` حتى عند وجود انحياز فعلي في البيانات | الخاصية المحمية غير موصولة أصلاً بخط `ColumnTransformer` أثناء بناء حالة الاختبار | كتابة اختبار سلبي بنموذج مُسرِّب (`include_region=True`) يثبت قدرة الاختبار على الفشل قبل اختبار النموذج المصحّح |
| **2. انجراف عمود صامت في الإنتاج** | هبوط مفاجئ في دقة التنبؤات دون أي استثناء `HTTP 500` | غياب `strict=True` في `Pandera` أو تغيّر ترتيب/نوع عمود في دفعة البيانات | تمرير كل دفعة `DataFrame` عبر `FEATURE_CONTRACT.validate(df, lazy=True)` قبل الاستدلال |
| **3. تضارب أرقام `scikit-learn` و`ONNX`** | اختلاف تصنيف بعض العينات الحدية بعد النشر | نسيان تحويل الأعمدة الرقمية إلى `float32` أو تفعيل `zipmap=True` افتراضياً | توحيد `float32` وتعطيل `zipmap` والتحقق آلياً من `allclose(atol=1e-5)` في `CI` |
| **4. كسر قابلية التكرار عند إعادة التدريب** | تغير الأوزان وبصمة `SHA-256` بين تشغيلين متتاليين | استخدام عشوائية عالمية أو عدم تثبيت `random_state` وخيوط `ONNX Runtime` | تمرير `np.random.default_rng(seed)` وتثبيت `random_state` و`intra_op_num_threads=1` |
| **5. فشل اختبار البصمة على بطاقات `GPU`** | فشل متقطع في `CI` بين `T4` و`A100` رغم تطابق الجودة | الجمع الذري العائم في `CUDA/cuDNN` غير تجميعي (`Non-Associative`) | تطبيق سياسة `CUDA`: تفعيل `torch.use_deterministic_algorithms(True)` و`CUBLAS_WORKSPACE_CONFIG=:4096:8` واستبدال المساواة التامة بتسامح `atol=1e-4` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) طبقات الهرم الأربع كاملة: التحقق عبر `Pandera`، تدريب وتصدير `ColumnTransformer + LogisticRegression` إلى `ONNX` وإثبات التكرار والتكافؤ، مقارنة النموذج المُسرِّب بالنموذج العادل في اختبار الثبات والرتابة والشرائح، وفحص عقد الحتمية بين `CPU` و`CUDA`.

```bash
# تشغيل هرم الاختبارات الأربع بالكامل
PYTHONDONTWRITEBYTECODE=1 python3 examples/ml_test_pyramid.py

# تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_pyramid_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية هرم الاختبارات وحدود `CPU` مقابل `GPU/cuDNN` (25 دقيقة):** فهم سبب عجز اختبارات الوحدة التقليدية وموازنة الحتمية عبر العتاد.
2. **عقود `Pandera` الصارمة (35 دقيقة):** بناء `DataFrameSchema` واختبار فشل الأعمدة الناقصة/الإضافية والقيم غير المنتهية والفئات الخارجة عن العقد.
3. **تصدير `ONNX` وكشف التسرّب السلوكي (40 دقيقة):** تشغيل مقارنة النموذج المُسرِّب (`include_region=True`) مقابل النموذج المصحّح (`include_region=False`) في [`notebook.ipynb`](notebook.ipynb).
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Pandera Official Documentation — DataFrame Schema Validation](https://pandera.readthedocs.io/en/stable/) — المرجع الرسمي لعقود بيانات `pandas` واكتشاف انجراف المخطط (`Schema Drift`) برمجياً.
- [pytest Official Documentation](https://docs.pytest.org/en/stable/) — كتابة التجهيزات (`Fixtures`) المعزولة وبوابات الاختبار المتوازية في بايثون.
- [scikit-learn User Guide — Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html) — تجنّب تسرّب البيانات (`Data Leakage`) وضمان الحتمية في خطوط `Pipeline` و`ColumnTransformer`.
- [PyTorch Notes — Reproducibility (CPU vs. CUDA & cuDNN Determinism)](https://pytorch.org/docs/stable/notes/randomness.html) — المرجع الرسمي لحدود الحتمية بين المعالج المركزي وبطاقات الرسوميات وضبط `CUBLAS_WORKSPACE_CONFIG`.
- [Google Research — The ML Test Score Rubric](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — المعيار الهندسي لجاهزية اختبارات البيانات والنماذج والبنية التحتية للإنتاج.
- [Made With ML — Testing ML Systems](https://madewithml.com/courses/mlops/testing/) — أمثلة تطبيقية لاختبارات الثبات (`Invariance`) والاتجاه (`Directional`) والشرائح.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Pytest Tutorial: How to Test Python Code](https://www.youtube.com/watch?v=cHYq1MRoyI0) *(EN)* — شرح عملي لتصميم اختبارات `pytest` والتجهيزات (`Fixtures`) وتنظيم حزم الاختبار.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — دمج الاختبارات الآلية وقابلية التكرار في مشاريع تعلّم الآلة الإنتاجية.
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — إدارة سير عمل التكامل المستمر والتحقق الآلي قبل الدمج.

[المحطة السابقة: أساسيات الحاويات Docker](../04-docker-fundamentals/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى](../project-dockerized-model-api/README.md) · [المحطة التالية: تتبع تجارب التعلم الآلي](../../level-2-intermediate/06-experiment-tracking/README.md)
