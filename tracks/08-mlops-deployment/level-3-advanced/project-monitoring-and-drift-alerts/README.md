[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: عمليات النماذج اللغوية ومراقبة الاستدلال](../15-llmops-and-inference-observability/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)

# مشروع المستوى المتقدم — نظام مراقبة وتنبيهات انحراف النماذج وإعادة التدريب الآلي (`Monitoring and Drift Alerts`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — مشروع المستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **600 دقيقة (`10 ساعات`)** (`120 د` محرك الانحراف متعدد الإشارات `KS + PSI + JS + Chi2` ومخزن الحداثة `TTL` ومقاييس `Prometheus` المعزولة + `120 د` موجه التنبيهات المنقّح من الأسرار وبيانات `PDPL` ومنع التكرار + `180 د` خط إعادة التدريب الحقيقي `Pandera -> sklearn -> ONNX -> MLflow 3.x @challenger/@champion/@rollback` + `180 د` خدمة `FastAPI` بدورة حياة `lifespan` وملف `compose.yaml` وحزمة اختبارات القبول) |
| **بيئة التشغيل** | `local_docker` (جميع اختبارات `pytest` و`MLflow SQLite` و`httpx.ASGITransport` تعمل محلياً على `CPU` داخل `tmp_path` دون ترك أي `mlruns/` متبقية، مع `starter/compose.yaml` جاهز لتشغيل الخدمة و`Prometheus`) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المتقدم (`11`، `12`، `13`، `14`، `14b`، `15`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `scipy>=1.14`، `pandera>=0.22`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `mlflow-skinny>=2.18`، `sqlalchemy>=2.0`، `alembic>=1.13`، `prometheus-client>=0.21`، `httpx>=0.27`، `pandas>=2.2`، `numpy>=1.26`، `pyyaml>=6.0` |
| **الشهادة المقترحة** | [Microsoft AI-300 / Databricks Certified ML Associate](https://www.databricks.com/learn/certification/machine-learning-associate) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/compose.yaml`](starter/compose.yaml) · [`starter/drift_alert_service.py`](starter/drift_alert_service.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

## المشكلة الهندسية ونطاق المشروع

يدمج هذا المشروع الختامي قدرات المستوى المتقدم كاملةً في **منصة مراقبة انحراف وتنبيهات وإعادة تدريب آلي قابلة للتشغيل الفعلي**، تتجاوز المحاكاة السطحية عبر أربع ركائز مترابطة داخل [`starter/drift_ops_pkg/`](starter/drift_ops_pkg/):

1. **محرك كشف الانحراف متعدد الإشارات وحداثة الخصائص (`drift_monitor.py`):** يحسب اختبار `Kolmogorov-Smirnov` الآمن ضد القيم المكررة (`scipy.stats.ks_2samp`)، ومؤشر استقرار السكان `PSI` عبر `10` شرائح كمية مرجعية، ومسافة `Jensen-Shannon` المحدودة (`jensenshannon`)، واختبار مربع كاي (`chi2_contingency`) للخصائص الفئوية، مع التحقق من حداثة الخصائص `TTL` في `SQLite` وتصدير المقاييس عبر سجل **`prometheus_client.CollectorRegistry` معزول** (`/metrics`).
2. **موجه التنبيهات المنقّح ومنع تكرار الإشعارات (`alerts.py`):** يوجّه الأحداث حسب الخطورة (`HEALTHY -> log_only`، `WARNING -> slack_ticket`، `CRITICAL -> pagerduty_and_retrain`)، ويكبت التنبيهات المكررة ضمن نافذة زمنية عبر ساعة قابلة للحقن دون أي `time.sleep`، ويكتب سجل حوادث `JSONL` منقحاً من المفاتيح السحابية وبيانات `PDPL` السعودية (مع الحفاظ التام على معرّفات `OTel` السداسية والمسارات)، مع دعم إرسال `webhook` عبر `httpx`.
3. **خط إعادة التدريب الآلي وعزل البيانات الفاسدة (`retrainer.py`):** يخضع كل دفعة إعادة تدريب أولاً لبوابة **`Pandera` الصارمة (`strict=True`، `lazy=True`)**؛ فإذا احتوت قيماً شاذة أو مفقودة تُعزل فوراً في `quarantine_batches.jsonl` ويُمنع الترويج (`status="quarantined"`). أما الدفعة السليمة فتُدرّب عبر `scikit-learn` (`StandardScaler + LogisticRegression`) وتُصدّر إلى **`ONNX`** عبر `skl2onnx` مع التحقق من التكافؤ العددي أمام `onnxruntime`، ثم تُسجّل في **`MLflow 3.x`** (`SQLite` معزول عبر `SQLAlchemy` + `Alembic` مع `infer_signature`) تحت **`@challenger`** وتُرقّى ذرياً إلى **`@champion`** مع حفظ الإصدار السابق تحت **`@rollback`**.
4. **خدمة `FastAPI` حية وملف تشغيل `compose.yaml` (`app.py` + `compose.yaml`):** توفّر دورة حياة `lifespan` ومسارات `/healthz` و`/readyz` و`/v1/monitor/evaluate` و`/v1/retrain/trigger` و`/metrics`، إلى جانب ملف [`starter/compose.yaml`](starter/compose.yaml) المدقق آلياً عبر `PyYAML`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد التشغيلي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مراقبة الانحراف والتنبيه** | إشارات مجمّعة (`KS + PSI + JS + TTL`) + `Prometheus` + تنبيهات منقّحة مع منع التكرار | `Evidently AI` مع `Grafana` للوحات التقارير التفاعلية عبر عشرات الخصائص | الاعتماد على `PSI` وحده أو إطلاق نداء طوارئ من نافذة شاذة وحيدة |
| **تأمين بيانات إعادة التدريب** | بوابة **`Pandera`** مع مسار عزل (`Quarantine`) قبل لمس النموذج الحي | `Great Expectations` عند الحاجة لتقارير توثيق مشتركة مع فرق التحليل | تدريب نموذج جديد مباشرة على بيانات فاسدة مما يسمّم النموذج الإنتاجي |
| **إدارة الإصدارات والترقية** | **`MLflow 3.x`** بالأسماء المستعارة (`@challenger`، `@champion`، `@rollback`) + تصدير `ONNX` | `Databricks Unity Catalog` لنفس معمارية الأسماء المستعارة على نطاق مؤسسي | استخدام واجهة المراحل المهجورة (`Stages`) أو الكتابة فوق النموذج الحي بلا `@rollback` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفعّل **إعادة التدريب التلقائية الفورية بدون موافقة بشرية** على أنظمة عالية المخاطر التنظيمية (مثل القرارات الائتمانية أو الطبية الحساسة) بمجرد ارتفاع `PSI` وحده قبل وصول التسميات الحقيقية (`Delayed Ground Truth`). في هذه الحالات، اجعل بوابة الانحراف تحفّز تدريب `@challenger` تلقائياً وتُعدّ تقرير المقارنة وتقف عند خطوة الترقية حتى يعتمد مهندس النموذج الانتقال إلى `@champion`.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    WIN["Production Window<br/>POST /v1/monitor/evaluate"] --> MON["1. DriftMonitorEngine<br/>KS + 10-Bin PSI + JS + Chi2 + TTL"]
    MON --> PROM["2. Isolated Prometheus<br/>GET /metrics"]
    MON --> ALT["3. AlertDispatcher<br/>Scrub Secrets/PDPL + Dedup + JSONL"]
    ALT -- "CRITICAL" --> RET["4. POST /v1/retrain/trigger<br/>Pandera Contract Gate"]
    RET -- "Invalid Batch" --> QRN["Quarantine JSONL<br/>@champion Protected"]
    RET -- "Valid Batch" --> MLF["5. sklearn -> skl2onnx -> ORT Parity<br/>MLflow 3.x @challenger -> @champion / @rollback"]
```

### المعادلات الحاكمة لكشف الانحراف وقرار الترقية

1. **مؤشر استقرار السكان (`PSI`) وإحصاء `Kolmogorov-Smirnov` (`KS`):**
   يقارن `PSI` توزيع الشرائح الكمية المرجعية $r_i$ بتوزيع الإنتاج $p_i$، بينما يقيس `KS` أقصى انحراف بين دالتي التوزيع التراكمي التجريبيتين:

$$\text{PSI} = \sum_{i=1}^{B} (p_i - r_i)\ln\!\left(\frac{p_i}{r_i}\right), \qquad D_{\text{KS}} = \sup_{x} \left|\, F_{\text{ref}}(x) - F_{\text{cur}}(x) \,\right|$$

2. **بوابة الترقية الذرية إلى `@champion` بعد اجتياز `Pandera` والتكافؤ العددي `ONNX`:**

$$\text{Promote} \iff \text{PanderaValid} \;\land\; \left(\max_{i,c}\left|P_{\text{sk}} - P_{\text{ORT}}\right| \le 10^{-4}\right) \;\land\; \left(F_{1,\text{cand}} \ge \max\!\bigl(F_{1,\min},\, F_{1,\text{champ}} - \delta_{F_1}\bigr)\right)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عاصفة تنبيهات متكررة (`Alert Fatigue`)** | مئات الرسائل المتطابقة خلال دقائق أثناء انحراف مستمر | غياب نافذة منع التكرار (`dedup_window_seconds`) حسب `(model_id, severity, reason)` | تفعيل منع التكرار في `AlertDispatcher` وتسجيل `deduplicated=True` |
| **2. تسمّم النموذج الحي بدفعة بيانات فاسدة** | هبوط مفاجئ في دقة النموذج فور اكتمال إعادة التدريب الليلي | غياب بوابة عقد `Pandera` قبل مرحلة `fit()` | عزل الدفعات المخالفة في `quarantine_batches.jsonl` وإبقاء `@champion` دون مساس |
| **3. تسرّب مفاتيح أو أرقام جوال في حمولات التنبيه** | ظهور `sk-proj-` أو `+9665...` في قناة `Slack` أو سجل `JSONL` | تمرير حقل `debug_note` الخام مباشرة دون تنقيح بنيوي | تمرير جميع الحقول النصية عبر `scrub_alert_text()` الآمن ضد طمس معرّفات `OTel` |
| **4. تعارض `Prometheus` أو تسرب `mlruns/` في الاختبارات** | خطأ `Duplicated timeseries` أو تلوث مجلد المشروع بملفات `mlflow.db` | استخدام السجل العام في `Prometheus` أو مسار `MLflow` افتراضي | عزل `CollectorRegistry()` وتوجيه `MlflowClient` إلى `sqlite:///{tmp_path}` دائماً |
| **5. تمرير ملف `compose.yaml` بصور `:latest` أو بلا مجس صحي** | تعطل النشر في البيئة المشتركة أو صعوبة التراجع | غياب التحقق الآلي من ملف التشغيل `compose.yaml` | تشغيل `audit_compose_yaml()` ضمن اختبارات القبول للتحقق من تثبيت الصور والمجسات الصحية |

---

## بنية ملفات البداية والتشغيل (`starter/`)

```bash
# 1. تشغيل دورة المراقبة والتنبيه وإعادة التدريب الكاملة في مسار مؤقت معزول
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 starter/drift_alert_service.py

# 2. تشغيل حزمة اختبارات القبول الكاملة (15 اختباراً حتمياً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **دقة كشف الانحراف (`KS / PSI / JS / Chi2`) وفحص `TTL`** | 25% | تمييز النوافذ السليمة والمعتدلة والحرجة وكشف تقادم الخصائص في `SQLite` |
| **توجيه التنبيهات والتنقيح ومنع التكرار و`Prometheus`** | 25% | `0` أسرار أو بيانات `PDPL` مسربة مع الحفاظ على `OTel Trace IDs`، وتصدير `/metrics` المعزول |
| **خط إعادة التدريب الآلي (`Pandera -> ONNX -> MLflow 3.x`)** | 30% | عزل الدفعة الفاسدة دون المساس بالنموذج `@champion`، وترقية الدفعة السليمة مع حفظ `@rollback` وتكافؤ `ONNX` |
| **خدمة `FastAPI` وملف `compose.yaml` وجودة الاختبارات** | 20% | اجتياز جميع `15` اختباراً في `tests/test_capstone.py` و`audit_compose_yaml()` دون أي بقايا `mlruns/` |

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Microsoft AI-300 / Databricks Certified ML Associate](https://www.databricks.com/learn/certification/machine-learning-associate) — الشهادة المقترحة لإتقان تشغيل خطوط تعلّم الآلة والمراقبة وسجل النماذج في الإنتاج.
- [SciPy Official Docs — `scipy.stats.ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) — المرجع الرسمي لاختبار `Kolmogorov-Smirnov` ثنائي العينات.
- [Pandera Official Docs — DataFrame Schemas](https://pandera.readthedocs.io/en/stable/dataframe_schemas.html) — بناء عقود البيانات الصارمة وبوابات العزل قبل التدريب.
- [MLflow Official Docs — ML Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — إدارة الأسماء المستعارة `@challenger` و`@champion` و`@rollback` في `MLflow 3.x`.
- [sklearn-onnx (`skl2onnx`) Official Docs](https://onnx.ai/sklearn-onnx/) — تصدير خطوط `scikit-learn` إلى صيغة `ONNX` والتحقق من التكافؤ العددي.
- [Prometheus Python Client Official Docs](https://prometheus.github.io/client_python/) — تصدير مقاييس الخدمة عبر `CollectorRegistry` معزول.
- [FastAPI Official Docs — Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) — تهيئة وإغلاق موارد الخدمة بأمان داخل `lifespan`.
- [Docker Official Docs — Compose File Reference](https://docs.docker.com/reference/compose-file/) — مواصفات بناء ملف `compose.yaml` بمجسات صحية وشبكات معزولة.

---

## قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع `15` اختباراً في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات أو ملفات `mlruns/` متبقية.
- [ ] التحقق من نجاح [`starter/drift_alert_service.py`](starter/drift_alert_service.py) وسلامة [`starter/compose.yaml`](starter/compose.yaml).
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)
