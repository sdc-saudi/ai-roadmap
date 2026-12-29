[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [المحطة السابقة: الحوكمة وبوابات الإطلاق الإنتاجي](../19-governance-and-release-gates/README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

# مشروع التخرج للمستوى المحترف — منصة قابلة للتوسع لتقديم النماذج (`Scalable Model Serving Platform`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — مشروع التخرج النهائي (`Level 4 Graduation Capstone`) |
| **الوقت الواقعي** | **1200 دقيقة (`20 ساعة`)** (`240 د` سجل `MLflow 3.x` المعزول وتصدير `ONNX + safetensors + SHA-256` + `240 د` موجه الكناري والظل مع التراجع التلقائي وتطبيق `FastAPI` الحي وبوابة `SSE` + `240 د` مراقبة `Prometheus` المعزولة وتتبّع `OpenTelemetry gen_ai.*` وتنقيح `PDPL` الآمن + `240 د` كشف الانحراف `KS + PSI` وبوابة الإطلاق ككود + `240 د` تغليف `Docker` متعدد المراحل و`compose.yaml` وقواعد `PrometheusRule` ولوحة `Grafana` ومخطط `Locust` واختبارات القبول) |
| **بيئة التشغيل** | `local_docker` (جميع اختبارات القبول عبر `httpx.ASGITransport` و`MLflow SQLite` و`ONNX Runtime` تعمل محلياً على `CPU` في أقل من `15` ثانية داخل `tmp_path` بلا أي بقايا `mlruns/`، مع `starter/compose.yaml` جاهز لتشغيل مكدس الإنتاج الكامل `api + mlflow + prometheus + grafana`) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المحترف (`16`، `17`، `18`، `19`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `safetensors>=0.4`، `mlflow-skinny>=2.18`، `prometheus-client>=0.21`، `opentelemetry-sdk>=1.27`، `scipy>=1.14`، `pyyaml>=6.0`، `numpy>=1.26` |
| **الشهادة المقترحة** | [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/adr_pdpl_finops.md`](starter/adr_pdpl_finops.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/compose.yaml`](starter/compose.yaml) · [`starter/serving_platform.py`](starter/serving_platform.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

## الرؤية المعمارية ونطاق مشروع التخرج

يمثل هذا المشروع التتويج العملي الشامل لمسار **النشر وعمليات التعلّم الآلي (`08-mlops-deployment`)** — حيث يوحّد كافة المحطات (`01` إلى `19`) في **منصة تقديم نماذج `ML` ونماذج لغوية (`LLM`) إنتاجية واحدة** متعددة الخدمات، مبنية بهيكلة حزم نظيفة داخل [`starter/platform_pkg/`](starter/platform_pkg/app.py):

1. **سجل النماذج وسلسلة الإمداد الموثّقة (`registry.py`):** يدرّب خط `scikit-learn` حتمي، ويصدّره إلى **`ONNX`** عبر `skl2onnx` وإلى حزمة أوزان **`safetensors`** خالية من `pickle`، ويولّد بيان بصمات `SHA-256` (`manifest.json`)، ويدير الأسماء المستعارة **`@champion` و`@challenger` و`@rollback`** داخل **`MLflow 3.x`** على قاعدة `SQLite` معزولة بالكامل.
2. **موجه النشر الكناري والتنفيذ في الظل (`router.py`):** يوزّع حركة `/v1/predict` توزيعاً ملتصقاً حتمياً (`Sticky SHA-256 Bucketing`) بين `@champion` و`@challenger`، ويشغّل مقارنات الظل (`Shadow Comparison`) دون تعطيل استجابة العميل، وينفّذ **تراجعاً تلقائياً فورياً (`Canary Auto-Rollback` إلى `0%`)** عند خرق عتبة أخطاء الكناري مع تقديم بديل آمن من `@champion`.
3. **الخدمة الحية وبوابة البث المتدفق (`app.py`):** تطبيق **`FastAPI`** بدورة حياة `lifespan` يوفّر مسارات `/healthz` و`/readyz` و`/metrics` و`/v1/predict` (استدلال `ONNX Runtime` حقيقي) و`/v1/chat/completions` (بث غير متزامن `text/event-stream SSE` بسمات `TTFT` و`TPOT`) و`/v1/drift/evaluate` و`/v1/release/gate`.
4. **المراقبة المعزولة وتنقيح `PDPL` الآمن (`telemetry.py`):** يصدر مقاييس `Prometheus` عبر **`CollectorRegistry()` معزول** ومقاطع تتبع **`OpenTelemetry SDK`** بسمات `gen_ai.*` ومزود محلي لا يتصادم في الاختبارات المتوازية، مع منقّح `PDPL` والأسرار الآمن ضد طمس معرّفات `OTel` السداسية (`32` خانة) وبصمات `SHA-256` (`64` خانة).
5. **كشف الانحراف وبوابة الإطلاق ككود (`drift_and_gate.py`) ومكدس التشغيل (`Docker / Compose / Monitoring / Locust`):** يدمج اختبار `scipy.stats.ks_2samp` الآمن ضد التكرار ومؤشر `PSI` بعشر شرائح مع بوابة إطلاق تتحقق من عدم تراجع الدقة وسلامة `safetensors/SHA-256` والثغرات وإقامة البيانات السعودية قبل ترقية `@challenger -> @champion` ذرياً، إلى جانب `Dockerfile` متعدد المراحل عبر `uv` و`UID 10001` ومكدس `compose.yaml` (`api` و`mlflow` و`prometheus` و`grafana`) وقواعد `PrometheusRule` ولوحة `Grafana` ومخطط `Locust` ووثيقة القرار المعماري [`starter/adr_pdpl_finops.md`](starter/adr_pdpl_finops.md).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **التخزين وسجل النماذج** | **`MLflow 3.x`** بالأسماء المستعارة (`@champion / @challenger / @rollback`) + صيغ **`ONNX` / `safetensors`** موثقة ببصمة `SHA-256` | `Databricks Unity Catalog` أو `Vertex AI Model Registry` في المؤسسات السحابية المدارة | حفظ أوزان `pickle` أو ترقية إصدار جديد بالكتابة فوق الإصدار الحي بلا `@rollback` |
| **توجيه المرور وتقليل المخاطر** | **توجيه كناري ملتصق (`Sticky Canary`) + تنفيذ في الظل (`Shadow`) + تراجع تلقائي** مرتبط بمعدل استهلاك ميزانية الأخطاء | نشر أزرق-أخضر (`Blue-Green`) للخدمات التي تفرض تطابقاً كاملاً للنسخة عبر جميع المستخدمين | فتح `100%` من المرور لمرشح جديد قبل اجتياز الظل والكناري وبوابة الإطلاق |
| **المراقبة والحوكمة** | `Prometheus` + قواعد `PrometheusRule` مزدوجة النوافذ + تتبّع `OpenTelemetry gen_ai.*` منقّح وفق `PDPL` | `Datadog LLM Observability` أو `Grafana Cloud` لتقليل عبء تشغيل البنية التحتية | تسجيل مدخلات المستخدمين الخام أو الاعتماد على تنبيه أحادي النافذة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبدأ بمكدس متعدد الخدمات من أربع حاويات وبث `SSE` وتوجيه كناري وظل لنموذج داخلي تجريبي يخدم عشرة مستخدمين مرة واحدة أسبوعياً؛ ابدأ بخدمة `FastAPI + ONNX` وحيدة داخل حاوية نظيفة مع اختبارات قبول وبوابة `SHA-256`، ثم فعّل الكناري و`PrometheusRule` ومكدس المراقبة الكامل عندما تصبح الخدمة مساراً حرجاً يلتزم باتفاقية توفر `SLO`.

---

## المعمارية المتكاملة للمنصة (`End-to-End Platform Architecture`)

```mermaid
flowchart LR
    CLI["Client / Locust Load"] --> API["FastAPI Gateway<br/>/v1/predict · /v1/chat/completions (SSE)"]
    API --> RTR["Sticky Canary & Shadow Router<br/>Auto-Rollback on Breach"]
    RTR --> ORT["ONNX Runtime CPU Engine<br/>@champion & @challenger"]
    REG["MLflow 3.x SQLite Registry<br/>ONNX + safetensors + SHA-256"] --> ORT
    API --> TEL["Isolated Prometheus (/metrics)<br/>+ OTel gen_ai.* (PDPL-Scrubbed)"]
    TEL --> PROM["PrometheusRule (1h+5m / 6h+30m)<br/>+ Grafana Dashboard"]
    API --> DRF["POST /v1/drift/evaluate<br/>KS + 10-Bin PSI"]
    DRF --> GATE["POST /v1/release/gate<br/>5-Gate Policy -> Promote @champion"]
    GATE --> REG
```

### المعادلات الحاكمة للتشغيل الآمن والانحراف ومعدل استهلاك ميزانية الأخطاء

1. **معدل استهلاك ميزانية الأخطاء المقترن بنافذتين (`Paired Burn Rate`):**

$$\text{BR}_{W} = \frac{e_{W}}{1 - \text{SLO}}, \qquad \text{FastPage} \iff (\text{BR}_{1\text{h}} \ge 14.4) \land (\text{BR}_{5\text{m}} \ge 14.4)$$

2. **الاستقرار الإحصائي وبوابة الترقية الذرية إلى `@champion`:**

$$\text{PSI} = \sum_{i=1}^{B} (p_i - r_i)\ln\!\left(\frac{p_i}{r_i}\right), \qquad \text{Promote} \iff (\Delta F_1 \ge -0.005) \land \text{SHA256\_OK} \land (\text{CVE}_{\text{crit}} = 0) \land (\text{PSI} \le 0.10) \land \text{PDPL\_OK}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب بيانات `PDPL` إلى تتبع `OpenTelemetry`** | ظهور أرقام جوال `+9665...` أو هويات وطنية في سمات `gen_ai.*` | تسجيل نص الطلب الخام دون تمريره عبر منقّح بنيوي آمن | تمرير كل حقل نصي عبر `scrub_pdpl_and_secrets()` والتحقق في اختبارات القبول من بقاء `trace_id` سالماً |
| **2. ترقية نموذج تالف أو معدّل الأوزان إلى `@champion`** | فشل الاستدلال أو تباين المخرجات بعد الترقية | غياب فحص `SHA-256` لملفي `.onnx` و`.safetensors` قبل تبديل الاسم المستعار | استدعاء `verify_version_integrity()` داخل `POST /v1/release/gate` وحظر الترقية عند أي عبث |
| **3. تضرر العملاء عند تعطل إصدار كناري جديد** | تلقي `25%` من المستخدمين أخطاء `500` متواصلة | عدم وجود بديل فوري (`Fallback`) وتراجع تلقائي عند ارتفاع أخطاء الكناري | إسقاط وزن الكناري إلى `0%` تلقائياً عبر `CanaryShadowRouter.record_canary_outcome()` وتقديم نتيجة `@champion` |
| **4. تلوث المستودع بملفات `mlruns/` أو تصادم `Prometheus`** | فشل الاختبارات المتوازية بخطأ `Duplicated timeseries` | استخدام السجل العام في `Prometheus` أو مسار `MLflow` افتراضي | عزل `CollectorRegistry()` و`TracerProvider()` وتوجيه `SQLite` إلى `tmp_path` دائماً |

---

## دليل التشغيل والتحقق (`Runbook`)

```bash
# 1. تشغيل الاختبار الدخاني الكامل للمنصة وتدقيق ملفات التشغيل (YAML / Grafana)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 starter/serving_platform.py

# 2. تشغيل حزمة اختبارات القبول الكاملة (14 اختباراً حتمياً عبر httpx.ASGITransport)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_capstone.py
```

---

## معايير القبول والتقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | مؤشر القبول الآلي |
| :--- | :---: | :--- |
| **سجل `MLflow 3.x` وتكامل `ONNX + safetensors + SHA-256`** | 25% | استدلال `ONNX` فعلي مع كشف أي عبث في ملف الأوزان قبل الترقية وحفظ `@rollback` |
| **توجيه الكناري والظل والتراجع التلقائي وبث `SSE`** | 25% | التوجيه الملتصق، تسجيل فروقات الظل، التراجع التلقائي إلى `0%`، وبث `text/event-stream` مكتمل |
| **المراقبة المعزولة (`Prometheus + OTel gen_ai.*`) وتنقيح `PDPL`** | 25% | تصدير `/metrics` المعزول، سمات `TTFT/TPOT`، وحجب الأسرار وبيانات `PDPL` بلا مساس بمعرّف `trace_id` |
| **بوابة الإطلاق وملفات الإنتاج (`Docker / Compose / Rules / Grafana / Locust / ADR`)** | 25% | اجتياز جميع `14` اختباراً في `tests/test_capstone.py` و`0` صور `:latest` و`0` ملفات `mlruns/` متبقية |

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) — الشهادة الاحترافية المعتمدة لتصميم وتشغيل منصات تعلّم الآلة القابلة للتوسع في الإنتاج.
- [FastAPI Official Documentation](https://fastapi.tiangolo.com/) — بناء خدمات الاستدلال غير المتزامنة وبث `StreamingResponse` ودورات حياة `lifespan`.
- [MLflow Official Docs — Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — إدارة الإصدارات والأسماء المستعارة `@champion` و`@challenger` و`@rollback`.
- [Hugging Face Official Docs — Safetensors](https://huggingface.co/docs/safetensors/en/index) — حفظ الأوزان بأمان عالٍ بلا شيفرة قابلة للتنفيذ.
- [OpenTelemetry Official Docs — GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — السمات القياسية لتتبع بوابات النماذج اللغوية (`gen_ai.*`).
- [Prometheus Python Client Official Docs](https://prometheus.github.io/client_python/) — تصدير المقاييس المعزولة عبر `CollectorRegistry`.
- [Docker Official Docs — Compose File Reference](https://docs.docker.com/reference/compose-file/) — توصيف مكدس الخدمات المتعددة والمجسات الصحية والشبكات المعزولة.

---

## إتمام مسار النشر وعمليات التعلّم الآلي (`Track 08 Graduation`)

تهانينا بإتمام جميع محطات ومشاريع **مسار النشر وعمليات التعلّم الآلي (`08-mlops-deployment` — `21` محطة + `4` مشاريع تطبيقية)**!

- [ ] اجتياز جميع اختبارات القبول في [`tests/test_capstone.py`](tests/test_capstone.py) دون تحذيرات أو بقايا `mlruns/`.
- [ ] مراجعة سجل القرار المعماري [`starter/adr_pdpl_finops.md`](starter/adr_pdpl_finops.md) وتشغيل [`starter/serving_platform.py`](starter/serving_platform.py).
- [ ] توثيق إنجاز المسار في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومراجعة خطة التحضير لشهادة **`Google Cloud Professional Machine Learning Engineer`** في [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md).

[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [الشهادات](../../../../CERTIFICATIONS.md)
