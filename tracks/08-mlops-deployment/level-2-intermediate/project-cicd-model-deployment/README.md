[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المحطة السابقة: البنية كشيفرة وKubernetes لتعلّم الآلة](../10b-iac-and-kubernetes-for-ml/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)

# مشروع المستوى المتوسط — نشر آلي للنموذج عبر `CI/CD` والتسليم التدريجي (`CI/CD Model Deployment`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — مشروع المستوى المتوسط (`Level 2 Capstone`) |
| **الوقت الواقعي** | **600 دقيقة (`10 ساعات`)** (`120 د` عقود `Pandera` وتدريب وتصدير `ONNX` وتسجيل `@challenger` في `MLflow 3.x` + `120 د` بوابة المقارنة الذهبية وترقية `@champion` وحفظ `@rollback` + `180 د` موجّه `FastAPI` ثنائي النسخ `Shadow` و`Canary` ومقاييس `Prometheus` والتراجع الآلي + `180 د` حزمة `Dockerfile` و`ml-cd.reference.yml` و`k8s-canary.yaml` واختبارات القبول) |
| **بيئة التشغيل** | `local_docker` (اختبارات `pytest` و`MLflow SQLite` و`httpx.ASGITransport` تعمل محلياً على `CPU` داخل `tmp_path` دون ترك أي `mlruns/` متبقية، مع `Dockerfile` و`k8s-canary.yaml` و`ml-cd.reference.yml` جاهزة للبناء والتشغيل) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المتوسط (`06`، `07`، `08`، `09`، `10`، `10b`) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `mlflow-skinny>=2.18`، `sqlalchemy>=2.0`، `alembic>=1.13`، `pandera>=0.22`، `pandas>=2.2`، `prometheus-client>=0.21`، `httpx>=0.27`، `numpy>=1.26`، `pyyaml>=6.0` |
| **الشهادة المقترحة** | [AWS Certified Cloud Practitioner (Cloud Fundamentals)](https://aws.amazon.com/certification/certified-cloud-practitioner/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/deploy_pipeline.py`](starter/deploy_pipeline.py) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/ml-cd.reference.yml`](starter/ml-cd.reference.yml) · [`starter/k8s-canary.yaml`](starter/k8s-canary.yaml) · [`tests/test_capstone.py`](tests/test_capstone.py) |

## المشكلة الهندسية ونطاق المشروع

يدمج هذا المشروع الختامي جميع مهارات المستوى الثاني (`06` إلى `10b`) في منصة **تسليم مستمر ونشر تدريجي حقيقية (`End-to-End ML CI/CD & Progressive Delivery`)** تستبدل بالكامل خطوط المحاكاة الصورية ومراحل سجل النماذج المهجورة بأربع ركائز قابلة للتنفيذ والتدقيق:

1. **التدريب المنضبط بالعقد والتسجيل في `MLflow 3.x` (`ml_cd_pkg/contracts.py` + `ml_cd_pkg/train_and_register.py`):** التحقق من مجموعتي التدريب والتقييم الذهبي بعقد `Pandera` صارم (`strict=True`، `lazy=True`)، وتدريب خط `StandardScaler + LogisticRegression` وتصديره إلى `ONNX` عبر `skl2onnx` مع إثبات التكافؤ العددي أمام `onnxruntime` (`atol <= 1e-5`)، وتسجيل الإصدار في قاعدة `SQLite` معزولة (`SQLAlchemy` + `Alembic`) تحت الاسم المستعار **`@challenger`** مع توقيع `infer_signature` وبصمات `git_sha` و`dataset_sha256` و`onnx_sha256` دون أي استدعاء لواجهة المراحل المهجورة.
2. **بوابة الترقية الذهبية والتراجع اللحظي (`ml_cd_pkg/promotion_gate.py`):** مقارنة `@challenger` أمام **النموذج الحالي في الإنتاج (`@champion`)** على العينة الذهبية (`F1`، زمن استدلال `p95` الفعلي، وتطابق توقيع الأعمدة وبصمة `SHA-256`). عند النجاح يُحفظ `@champion` السابق تحت **`@rollback`** ثم ينتقل **`@champion`** ذرياً إلى الإصدار الجديد؛ وعند الفشل يُوسم المرشح بوسم `gate_status=rejected` ويبقى `@champion` دون مساس.
3. **موجّه `FastAPI` ثنائي النسخ للتسليم التدريجي (`ml_cd_pkg/router_app.py`):** يحمّل جلستي `onnxruntime.InferenceSession` مستقلتين لكل من `@champion` و`@challenger`، ويوفر `/healthz` و`/readyz` و`/v1/predict` ومقاييس `/metrics` عبر `CollectorRegistry` معزول. ينفّذ مرحلة **الإطلاق الظلي (`Shadow / Dark-Launch`)** أولاً لقياس تباين التوقعات بصفر أثر على المستخدم، ثم يتدرج بأوزان الكناري (`10% -> 50% -> 100%`) عبر `httpx.ASGITransport` مع **تراجع آلي فوري** للزيارات وللمؤشر `@champion -> @rollback` عند خرق معدل الأخطاء أو زمن الاستجابة `p95`.
4. **حزمة الحاوية و`GitHub Actions` و`Kubernetes` الإنتاجية:** ملف [`starter/Dockerfile`](starter/Dockerfile) متعدد المراحل (`uv` + `UID 10001` + `exec CMD` + `HEALTHCHECK` حقيقي عبر `urllib.request.urlopen` إلى `/readyz`)، و[`starter/.dockerignore`](starter/.dockerignore)، وسير عمل [`starter/ml-cd.reference.yml`](starter/ml-cd.reference.yml) بمصادقة `OIDC` (`id-token: write`) وفحص `Trivy`/`SBOM`، وملف [`starter/k8s-canary.yaml`](starter/k8s-canary.yaml) متعدد المستندات (`Deployment` + `Service` + `PDB` + `HPA`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **سجل النماذج وبوابة الترقية** | `MLflow 3.x` بالأسماء المستعارة (`@champion`، `@challenger`، `@rollback`) + `infer_signature` + `SHA-256` | `Unity Catalog` في بيئات `Databricks` بنفس نمط الأسماء المستعارة | استخدام `transition_model_version_stage` المهجورة أو الترقية اليدوية بلا عينة ذهبية |
| **التسليم التدريجي والمقارنة الحية** | `Shadow` (صفر أثر) -> `Canary (10% -> 50% -> 100%)` مع تراجع آلي وفق `p95` ومعدل الأخطاء | `Blue/Green` عند تقييد تعقيد التوجيه مع توفر سعة مزدوجة مؤقتة | تبديل `100%` من الزيارات مباشرة إلى نسخة جديدة دون قياس ذيل الكمون والأخطاء |
| **أمن خط `CD` والحاوية** | `uv` متعدد المراحل + `UID 10001` + `Trivy SBOM` + مصادقة `OIDC` (`id-token: write`) | توقيع الصور عبر `Cosign` / `Sigstore` في الأنظمة التنظيمية الصارمة | تخزين مفاتيح سحابية ثابتة أو استخدام `:latest` أو فحص `HEALTHCHECK` صوري يطبع `ok` |
| **استضافة `Kubernetes` للكناري** | `Deployment` غير جذري (`readOnlyRootFilesystem: true`) + `PodDisruptionBudget` + `HPA autoscaling/v2` | `Cloud Run` بتقسيم زيارات مدمج (`Traffic Splitting`) للفرق الصغيرة | تشغيل نسخة واحدة بلا `PDB` أو غياب حدود المعالج والذاكرة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض خط تسليم كامل يجمع `MLflow Registry` + `Docker` + `Kubernetes` + `Shadow/Canary` على نموذج استكشافي أولي لم يثبت بعد قيمته التجارية أو على وظيفة تحليلية دورية تُشغّل مرة أسبوعياً دون واجهة استدلال حية (`Batch Scoring`). ابدأ بخط تدريب وتقييم حتمي واحد مع `Pandera` وبصمة `SHA-256`، ثم فعّل طبقة التسليم التدريجي والموجّه ثنائي النسخ فور وجود مستخدمين فعليين واتفاقية مستوى خدمة (`SLO`) ملزمة.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    DATA["1. Pandera Contract<br/>Train & Golden Splits"] --> TRAIN["2. train_and_register.py<br/>sklearn -> ONNX + MLflow @challenger"]
    TRAIN --> GATE{"3. promotion_gate.py<br/>F1 & p95 & Schema vs @champion"}
    GATE -- "Reject" --> KEEP["Tag rejected<br/>@champion Untouched"]
    GATE -- "Pass" --> PROM["4. Flip @champion<br/>Save Previous to @rollback"]
    PROM --> ROUTER["5. FastAPI ONNX Router<br/>Shadow -> Canary 10/50/100% + /metrics"]
    ROUTER -- "SLO Breach" --> RB["6. Auto-Rollback<br/>Traffic 0% + @champion -> @rollback"]
```

### المعادلات الحاكمة لبوابة الترقية والتسليم التدريجي

1. **شرط ترقية `@challenger` إلى `@champion` في بوابة السجل:**
   تُعتمد الترقية الذرية فقط إذا اجتاز المرشح حدود الجودة والكمون والتكافؤ العددي مجتمعةً:

$$\begin{aligned}
F_1(\text{challenger}) &\ge \max\!\bigl(F_{1,\min},\; F_1(\text{champion}) - \delta_{F_1}\bigr), \\
t_{p95}(\text{challenger}) &\le \tau_{p95,\text{gate}}, \qquad \Delta_{\text{parity}}(\text{sklearn}, \text{ORT}) \le 10^{-5}
\end{aligned}$$

2. **شرط استمرار مراحل الكناري أو التراجع الآلي الفوري:**
   عند كل وزن كناري $w_k \in \{10\%, 50\%, 100\%\}$، يُعاد توجيه `100%` من الزيارات إلى `@champion` فوراً (ويُستعاد `@rollback` عند الحاجة) إذا تحقق:

$$\hat{e}_{w_k} > e_{\max} \quad \lor \quad Q_{0.95}\!\left(\{t_i^{(w_k)}\}\right) > \tau_{p95,\text{router}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تراجع صامت بعد دمج تغيير في التدريب** | هبوط جودة التنبؤات في الإنتاج دون أخطاء `HTTP` | غياب مقارنة `@challenger` أمام `@champion` على العينة الذهبية قبل النشر | تمرير كل إصدار عبر `evaluate_and_promote_challenger` وحجب أي هبوط يتجاوز $\delta_{F_1}$ |
| **2. تعطل التراجع الفوري عند حادث كناري** | استغراق الاستعادة `30` دقيقة لإعادة بناء الصورة القديمة | الكتابة فوق `@champion` دون حفظ النسخة المستقرة السابقة في مؤشر `@rollback` | تعيين `@rollback` ذرياً قبل قلب `@champion` وربطه بدالة `instant_rollback_to_previous` |
| **3. تداخل مقاييس `Prometheus` بين الاختبارات والنسخ** | خطأ `ValueError: Duplicated timeseries in CollectorRegistry` | تسجيل المقاييس في السجل العام الافتراضي بدلاً من سجل معزول | تمرير `CollectorRegistry()` جديد لكل تطبيق في `create_canary_router_app` |
| **4. تسرّب ملفات `mlruns/` أو `mlflow.db` إلى المستودع** | اتساخ `git status` وتصادم اختبارات `pytest -n auto` | تشغيل `MlflowClient()` دون `tracking_uri` و`artifact_location` معزولين | عزل `mlflow.db` ومجلد المخرجات داخل `tmp_path` أو `TemporaryDirectory()` وإدراجها في `.dockerignore` |
| **5. تمرير ملفات حاوية أو `Kubernetes` مكسورة إلى الإنتاج** | فشل النشر متأخراً داخل بيئة `production` | الاكتفاء باختبار الكود دون تدقيق `Dockerfile` و`ml-cd.reference.yml` و`k8s-canary.yaml` | تشغيل `audit_capstone_infra()` آلياً ضمن اختبارات القبول لمنع `:latest` و`root` و`HEALTHCHECK` الصوري |

---

## بنية ملفات البداية والتشغيل (`starter/`)

```bash
# 1. تشغيل دورة التسليم الكاملة في مسار مؤقت معزول
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 python3 starter/deploy_pipeline.py

# 2. تشغيل حزمة اختبارات القبول الكاملة (16 اختباراً حتمياً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **عقود `Pandera` والتدريب وتصدير `ONNX` وتسجيل `MLflow 3.x`** | 25% | حتمية التدريب، تكافؤ `sklearn`/`ORT` ضمن `1e-5`، `infer_signature`، وتسجيل `@challenger` في `SQLite` معزول |
| **بوابة الترقية الذهبية وحفظ `@rollback`** | 25% | حجب المرشح المتدهور أو المخالف للتوقيع، ترقية المرشح السليم إلى `@champion`، والتراجع اللحظي عبر `@rollback` |
| **موجّه `FastAPI` (`Shadow` + `Canary`) ومقاييس `Prometheus`** | 30% | فحص `/healthz` و`/readyz` و`/metrics` المعزول، تنفيذ `Shadow` بصفر أثر، وتراجع آلي عند خرق الأخطاء أو `p95` |
| **صلابة `Dockerfile` و`.dockerignore` و`GitHub Actions` و`K8s`** | 20% | اجتياز `audit_capstone_infra()` وجميع `16` اختباراً في `tests/test_capstone.py` دون تحذيرات أو بقايا `mlruns/` |

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [AWS Certified Cloud Practitioner (Cloud Fundamentals)](https://aws.amazon.com/certification/certified-cloud-practitioner/) — الشهادة المقترحة لإتقان أساسيات البنية السحابية والأمن والنشر بعد المستوى المتوسط.
- [MLflow Official Docs — ML Model Registry & Aliases](https://mlflow.org/docs/latest/ml/model-registry/) — مرجع الأسماء المستعارة (`@champion`، `@challenger`، `@rollback`) والوسوم في `MLflow 3.x`.
- [GitHub Actions Docs — Security Hardening with OpenID Connect (`OIDC`)](https://docs.github.com/en/actions/concepts/security/openid-connect) — تأمين خطوط `CD` السحابية بلا مفاتيح ثابتة عبر `id-token: write`.
- [Kubernetes Docs — Deployments & Rolling Updates](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) — المرجع القياسي لإدارة التحديث التدريجي والمجسات الصحية في `Kubernetes`.
- [FastAPI Official Docs — FastAPI in Containers (`Docker`)](https://fastapi.tiangolo.com/deployment/docker/) — تغليف خدمات `FastAPI` في حاويات إنتاجية آمنة.
- [uv Official Guide — Using `uv` in Docker](https://docs.astral.sh/uv/guides/integration/docker/) — بناء حاويات بايثون متعددة المراحل باستخدام `uv` وذاكرة التخزين المؤقت `BuildKit`.

---

## قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع `16` اختباراً في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات أو ملفات `mlruns/` متبقية.
- [ ] التحقق من بناء [`starter/Dockerfile`](starter/Dockerfile) ومرور [`starter/ml-cd.reference.yml`](starter/ml-cd.reference.yml) و[`starter/k8s-canary.yaml`](starter/k8s-canary.yaml).
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

[فهرس المسار](../../README.md) · [المستوى المتوسط](../README.md) · [المستوى التالي: المتقدم](../../level-3-advanced/README.md)
