[المحطة السابقة: التنسيق وإعادة التدريب المجدول](../11-orchestration-and-scheduled-retraining/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md)

# المحطة 12 — المراقبة وكشف انحراف البيانات والنماذج (`Monitoring & Drift Detection`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/12-monitoring-and-drift-detection/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + محرك مراقبة متعدد الإشارات مع تصدير مقاييس `Prometheus` معزول |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` الفرق الإحصائي والعملي بين ضوضاء المدخلات غير الضارة وانحراف المفاهيم تحت تأخر التسميات الفعلية + `45 د` بناء المقاييس الحقيقية: `PSI` و`KS` الآمن مع التكرار و`Jensen-Shannon` و`Wasserstein` و`Chi-Squared` وإزاحة التضمينات + `45 د` تصدير المقاييس عبر `prometheus_client.CollectorRegistry` وبوابة كبح الإنذارات الكاذبة + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 11 — التنسيق وإعادة التدريب المجدول](../11-orchestration-and-scheduled-retraining/README.md) |
| **الحزم الفعلية** | `scipy>=1.14`، `numpy>=1.26`، `pandas>=2.2`، `pydantic>=2.9`، `prometheus-client>=0.21` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) · [`assignment.md`](assignment.md) · [`tests/test_drift_monitoring_checkpoint.py`](tests/test_drift_monitoring_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الإنتاج الحقيقية قد تتأخر **التسميات الفعلية (`Ground-Truth Labels`)** أياماً أو أسابيع (مثل كشف الاحتيال أو سداد القروض أو إلغاء الاشتراكات)، فإذا اعتمد الفريق على دقة التسميات وحدها اكتشف الانهيار بعد فوات الأوان؛ وعلى النقيض، إذا أطلق إعادة تدريب تلقائية عند كل تغيّر إحصائي في أي ميزة دخل عانى من **إرهاق التنبيهات (`Alert Fatigue`)** وأعاد التدريب على ضوضاء غير مؤثرة.

تُعدّ هذه المحطة المرجع الأساسي لكشف الانحراف في المسار الثامن، ويبني [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) **محرك مراقبة متعدد الإشارات (`MultiSignalDriftMonitor`)** يجمع بين الدقة الإحصائية والتشغيلية عبر أربع ركائز:

1. **مقاييس التوزيعات العددية والفئوية الحقيقية عبر `SciPy`:** حساب **مؤشر استقرار المجتمع (`PSI`)** عبر `10` فئات توزيع كمية (`10-Quantile Bins`) مع حد تنعيم $\varepsilon = 10^{-6}$ وحماية ضد الفئات المتطابقة، واختبار **كولموجوروف-سميرنوف (`scipy.stats.ks_2samp`)** الآمن مع القيم المتكررة (`Tie-Safe`)، ومسافة **جنسن-شانون (`scipy.spatial.distance.jensenshannon`)** المحدودة في $[0, 1]$، ومسافة **فاسرشتاين (`scipy.stats.wasserstein_distance`)** بوحدات الميزة الأصلية، واختبار **مربع كاي (`scipy.stats.chi2_contingency`)** للسمات الفئوية مع رصد الفئات الجديدة غير المرئية (`Unseen Categories`).
2. **انحراف درجات التنبؤ وإزاحة مركز التضمينات (`Prediction & Embedding Centroid Shift`):** مراقبة توزيع احتمالات النموذج ونسبة التنبؤات الإيجابية، وقياس مسافة جيب التمام (`Cosine Centroid Shift`) بين مركز تضمينات المرجع ومركز تضمينات الإنتاج لاكتشاف انحراف النصوص والصور.
3. **الفصل الصريح بين ضوضاء المدخلات غير الضارة وانحراف المفاهيم (`Harmless Covariate Noise` مقابل `Concept Drift`):** يميّز المحرك بين انحراف سمة غير سببية (مثل `ui_banner_jitter`) مع ثبات التنبؤات والتسميات الفعلية فيكبح إعادة التدريب (`HARMLESS_COVARIATE_NOISE` -> `LOG_NOISE_SUPPRESS_RETRAIN`)، وبين هبوط `F1` الحقيقي بعد وصول التسميات الفعلية المتأخرة حتى مع ثبات المدخلات (`CONCEPT_DRIFT_CONFIRMED` -> `PAGE_ONCALL_AND_TRIGGER_RETRAINING`).
4. **تصدير مقاييس `Prometheus` المعزول وحماية النوافذ (`CollectorRegistry` + `sustained_drift_gate`):** يسجّل المحرك كل مقياس داخل `CollectorRegistry()` معزول لمنع تلوث السجل العام، ويفرض حداً أدنى لحجم النافذة (`min_sample_size = 50`) وقاعدة تكرار النوافذ الحرجة المتتالية قبل استدعاء المناوب.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مقاييس السمات العددية** | الجمع بين **`PSI`** (للتأطير السريع) و**`Wasserstein` / `Jensen-Shannon`** (لحجم الأثر بوحدات مفهومة ومحدودة) | اختبار **`KS`** فقط بجانب حجم الأثر (`Effect Size`)؛ لأن قيمة $p$ تنهار إلى الصفر في العينات الضخمة لأدنى انحراف تافه | إطلاق تنبيه حرج بناءً على `ks_pvalue < 0.01` وحدها على نافذة فيها `100,000` صف |
| **مراقبة السمات الفئوية والتضمينات** | **`chi2_contingency`** + رصد الفئات الجديدة (`Unseen Categories`) + **إزاحة مركز التضمينات (`Cosine Shift`)** | اختبارات `MMD` متعددة النوى عند الحاجة لكشف انحراف التباين في فضاء تضمينات عالي الأبعاد | تحويل الفئات النصية إلى أرقام عشوائية وتطبيق `PSI` عليها |
| **إدارة تأخر التسميات الفعلية** | مستويان: تنبيهات بديلة (`Proxy Alerts`) للتدقيق الظلي، وإعادة تدريب مؤكدة عند ثبوت هبوط `F1` على التسميات المتأخرة | وسم عينة عشوائية صغيرة مبكراً (`Active Audit Labeling`) عند ارتفاع انحراف التنبؤات | الخلط بين ضوضاء ميزة ثانوية وبين تدهور دقة النموذج وإعادة التدريب آلياً بلا تمييز |
| **التخزين واللوحات (`Metrics Stack`)** | تصدير مؤشرات الانحراف كعدادات ومقاييس `Prometheus` (`CollectorRegistry`) + تقارير `Evidently` الدورية | منصات `Arize` أو `WhyLabs` فقط للفرق المؤسسية التي تدير عشرات النماذج المتوازية | حفظ تقارير `HTML` ضخمة لكل دقيقة دون مقاييس زمنية قابلة للربط بنظام التنبيهات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تعتمد على اختبارات الانحراف التوزيعي (`PSI` أو `KS`) على نافذة إنتاجية صغيرة جداً (`< 50` عينة)؛ لأن تقسيم `50` نقطة على `10` فئات توزيع يجعل كل فئة تضم أقل من `5` عينات فتقفز قيمة `PSI` عشوائياً فوق `0.25` وتغرق الفريق بإنذارات كاذبة. في الخدمات منخفضة الزيارات، وسّع النافذة الزمنية (يومية أو أسبوعية) وفعّل حارس `INSUFFICIENT_DATA` قبل حساب أي تباعد إحصائي.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    REF["Reference Window<br/>Features + Scores + Embeddings"] --> ENG["MultiSignalDriftMonitor<br/>PSI / KS / JS / Wasserstein / Chi2 / Cosine"]
    PROD["Production Window<br/>Guard: N >= 50"] --> ENG
    LBL["Delayed Ground-Truth Labels<br/>(Optional / Async)"] --> ENG
    ENG --> PROM["Isolated Prometheus<br/>CollectorRegistry Gauges"]
    ENG --> DIAG{"Attribution Engine"}
    DIAG -- "Non-Causal Shift Only" --> NOISE["HARMLESS_COVARIATE_NOISE<br/>Suppress Retrain"]
    DIAG -- "Causal / Pred / Emb Shift<br/>(No Labels Yet)" --> PROXY["PROXY_DRIFT_PENDING_LABELS<br/>Shadow Audit + Collect Labels"]
    DIAG -- "Delayed F1 Drop > 0.05" --> CONCEPT["CONCEPT_DRIFT_CONFIRMED<br/>Page On-Call + Trigger Retrain"]
```

### المعادلات الإحصائية الحاكمة للمراقبة متعددة الإشارات

1. **مؤشر استقرار المجتمع عبر `10` فئات توزيع (`Population Stability Index — PSI`):**
   بحساب نسب فئات التوزيع المرجعية $r_i$ والإنتاجية $p_i$ بعد التنعيم بحد $\varepsilon = 10^{-6}$ وإعادة التطبيع:

$$\text{PSI} = \sum_{i=1}^{B} (p_i - r_i) \ln\!\left(\frac{p_i}{r_i}\right)$$

2. **إحصائية كولموجوروف-سميرنوف ومسافة فاسرشتاين-1 (`KS` & `Wasserstein-1`):**
   تقيس إحصائية `KS` أقصى فجوة عمودية بين دالتي التوزيع التراكمي التجريبيتين $F_{\text{ref}}$ و$F_{\text{prod}}$، بينما تقيس مسافة فاسرشتاين التكلفة الكلية لنقل الكتلة الاحتمالية بوحدات الميزة نفسها:

$$D_{\text{KS}} = \sup_{x} \left| F_{\text{ref}}(x) - F_{\text{prod}}(x) \right|, \qquad W_1(F_{\text{ref}}, F_{\text{prod}}) = \int_{-\infty}^{+\infty} \left| F_{\text{ref}}(x) - F_{\text{prod}}(x) \right| \, dx$$

3. **مسافة جنسن-شانون (`Jensen-Shannon Distance`، الأساس `2`، محصورة في $[0, 1]$):**
   بوضع التوزيع الوسيط $m = \frac{1}{2}(r + p)$:

$$d_{\text{JS}}(r, p) = \sqrt{\frac{1}{2} D_{\text{KL}}(r \,\|\, m) + \frac{1}{2} D_{\text{KL}}(p \,\|\, m)} \in [0, 1]$$

4. **إزاحة مركز التضمينات بجيب التمام (`Embedding Cosine Centroid Shift`):**
   لمتوسط متجهات المرجع $\mu_{\text{ref}}$ ومتوسط متجهات الإنتاج $\mu_{\text{prod}}$:

$$\Delta_{\cos}(\mu_{\text{ref}}, \mu_{\text{prod}}) = 1 - \frac{\mu_{\text{ref}} \cdot \mu_{\text{prod}}}{\|\mu_{\text{ref}}\|_2 \, \|\mu_{\text{prod}}\|_2}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عاصفة إنذارات كاذبة من `ks_pvalue < 0.01`** | إطلاق عشرات التنبيهات اليومية رغم استقرار دقة النموذج | حساسية قيمة $p$ المفرطة لحجم العينة الكبير (`N > 10,000`) | الجمع بين قيمة $p$ وحجم الأثر الفعلي (`PSI >= 0.25` أو `JS >= 0.30`) مع بوابة تكرار النوافذ |
| **2. إعادة تدريب مكلفة بسبب ميزة غير سببية** | تشغيل خطوط إعادة تدريب أسبوعياً بعد تغيير بسيط في واجهة التطبيق | مراقبة كل الأعمدة بالتساوي دون وسم السمات غير السببية (`non_causal_features`) | تصنيف الميزة ضمن `HARMLESS_COVARIATE_NOISE` وكبح إعادة التدريب طالما التنبؤات والتسميات مستقرة |
| **3. انحراف مفاهيم صامت مع ثبات المدخلات** | هبوط ملموس في `F1` الفعلي بينما جميع مؤشرات `PSI` للمدخلات خضراء | تغيّر العلاقة الشرطية $P(Y \mid X)$ رغم ثبات توزيع المدخلات $P(X)$ | ربط خط استيعاب التسميات الفعلية المتأخرة بحساب `f1_drop` وتفعيل `CONCEPT_DRIFT_CONFIRMED` |
| **4. انهيار حساب `PSI` على فئات توزيع متطابقة أو فارغة** | أخطاء `ZeroDivisionError` أو قيم `NaN` أو `inf` في لوحة المراقبة | وجود قيم متكررة كثيفة (`Ties`) تطابق حدود الشرائح أو فئات فارغة في الإنتاج | إزالة الحدود المكررة عبر `np.unique` مع حارسي `-inf`/`+inf` وتطبيق حد التنعيم `eps = 1e-6` |
| **5. تضارب مقاييس `Prometheus` أثناء الاختبارات المتوازية** | استثناء `ValueError: Duplicated timeseries in CollectorRegistry` | تسجيل المقاييس في السجل العام `prometheus_client.REGISTRY` | إنشاء `CollectorRegistry()` معزول لكل مثيل من `DriftPrometheusExporter` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) أربعة سيناريوهات إنتاجية كاملة: نافذة سليمة (`HEALTHY`)، ضوضاء مدخلات غير سببية مكبوحة (`HARMLESS_COVARIATE_NOISE`)، انحراف متعدد الإشارات عددي وفئوي وتضميني مع تأخر التسميات (`PROXY_DRIFT_PENDING_LABELS`)، وانحراف مفاهيم مؤكد تحت التسميات الفعلية المتأخرة رغم ثبات المدخلات (`CONCEPT_DRIFT_CONFIRMED`)، مع تصدير نصي حي لمقاييس `Prometheus`.

```bash
# 1. تشغيل سيناريوهات المراقبة متعددة الإشارات وتصدير Prometheus محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/drift_monitoring_engine.py

# 2. تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_drift_monitoring_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **تأصيل أنواع الانحراف وتأخر التسميات الفعلية (25 دقيقة):** التمييز بين انحراف المدخلات (`Covariate`)، انحراف التنبؤات (`Prediction`)، وانحراف المفاهيم (`Concept`).
2. **تطبيق مقاييس `SciPy` الخمسة في [`notebook.ipynb`](notebook.ipynb) (45 دقيقة):** اختبار `PSI` و`KS` الآمن مع التكرار و`Jensen-Shannon` و`Wasserstein` و`Chi-Squared` وإزاحة مركز التضمينات.
3. **الفصل السببي وتصدير `Prometheus` وبوابة النوافذ المتتالية (45 دقيقة):** فحص مخرجات `CollectorRegistry` وتجربة كبح الضوضاء غير السببية والنبضات المفردة.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Evidently AI — Data & Prediction Drift Guide](https://www.evidentlyai.com/ml-in-production/data-drift) — دليل عملي لاختيار مقاييس الانحراف الإحصائية وتحديد عتبات الإنذار.
- [Evidently AI — Documentation Overview](https://docs.evidentlyai.com/introduction) — المرجع التطبيقي لتقارير مراقبة البيانات والنماذج في الإنتاج.
- [SciPy Docs — `scipy.stats.ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) — التوثيق الرسمي لاختبار كولموجوروف-سميرنوف لعيّنتين الآمن مع القيم المتكررة.
- [SciPy Docs — `scipy.spatial.distance.jensenshannon`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html) — مرجع مسافة جنسن-شانون المحدودة والمتماثلة بين التوزيعات.
- [SciPy Docs — `scipy.stats.wasserstein_distance`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html) — مرجع مسافة فاسرشتاين (مسافة نقل الكتلة) لتقدير حجم الانحراف بوحدات الميزة.
- [SciPy Docs — `scipy.stats.chi2_contingency`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html) — اختبار مربع كاي لتجانس السمات الفئوية.
- [Prometheus Python Client Documentation](https://prometheus.github.io/client_python/) — عزل `CollectorRegistry` وتصدير مقاييس الانحراف لأنظمة المراقبة.
- [Google Research — The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — معيار الجاهزية الإنتاجية لمراقبة البيانات والنماذج.

### شروحات مرئية منتقاة (YouTube)
- [Evidently AI — What Is ML Monitoring and Observability?](https://www.youtube.com/watch?v=Wfphz6TUikM) *(EN)* — شرح منهجي لأسس مراقبة النماذج ورصد انحراف البيانات والتنبؤات.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — ربط لوحات المراقبة والتنبيهات الآلية بخطوط الإنتاج.

[المحطة السابقة: التنسيق وإعادة التدريب المجدول](../11-orchestration-and-scheduled-retraining/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md)
