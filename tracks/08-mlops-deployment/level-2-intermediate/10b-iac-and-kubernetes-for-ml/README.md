[المحطة السابقة: أساسيات النشر السحابي](../10-cloud-deployment-basics/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: نشر آلي للنموذج عبر CI/CD](../project-cicd-model-deployment/README.md)

# المحطة 10b — البنية كشيفرة و`Kubernetes` لتعلّم الآلة (`IaC & Kubernetes for ML`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الصيغة** | معمل عملي (`Hands-on Lab` · `local_docker`) — ملفات `Kubernetes YAML` و`OpenTofu HCL` حقيقية ومدقّق سياسات برمجي دون دفتر سحابي |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` جدولة بطاقات `GPU` وتخصيص العقد عبر `Taints` و`Tolerations` وتصريف الذاكرة المشتركة `/dev/shm` + `45 د` بناء وتدقيق ملفات `Kubernetes` متعددة المستندات: `Deployment` و`Service` و`PodDisruptionBudget` و`HPA` + `40 د` بناء وحدة `OpenTofu` لتوفير مخزن النماذج المشفّر وهوية `OIDC` ومجموعة عقد `GPU` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 10 — أساسيات النشر السحابي](../10-cloud-deployment-basics/README.md) |
| **الحزم الفعلية** | `pyyaml>=6.0`، `pydantic>=2.9` |
| **ملفات العمل** | [`examples/k8s/ml-serving.yaml`](examples/k8s/ml-serving.yaml) · [`examples/opentofu/main.tf`](examples/opentofu/main.tf) · [`examples/opentofu/variables.tf`](examples/opentofu/variables.tf) · [`examples/opentofu/outputs.tf`](examples/opentofu/outputs.tf) · [`examples/k8s_iac_policy_audit.py`](examples/k8s_iac_policy_audit.py) · [`assignment.md`](assignment.md) · [`tests/test_k8s_iac_checkpoint.py`](tests/test_k8s_iac_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

الاعتماد على النقر اليدوي في لوحة السحابة (`ClickOps`) لإنشاء حاويات التخزين وأدوار الهوية وعقد `GPU` يؤدي إلى انحراف بيئات التشغيل بين `staging` و`production` ويفتح ثغرات أمنية خطيرة (مثل مخازن نماذج عامة غير مشفّرة أو حاويات تعمل بصلاحية `root` ووسم `:latest`). يسدّ هذا المعمل فجوة `Kubernetes` و**البنية التحتية كشيفرة (`Infrastructure as Code`)** بثلاث لبنات حقيقية على القرص:

1. **ملف `Kubernetes` متعدد المستندات لاستدلال `ML` على `GPU` ([`examples/k8s/ml-serving.yaml`](examples/k8s/ml-serving.yaml)):** يجمع في ملف واحد موثّق عبر `yaml.safe_load_all` أربع موارد إنتاجية متكاملة:
   - **`Deployment`:** صورة مثبّتة الإصدار (حظر قاطع لوسم `:latest`)، طلبات وحدود **`nvidia.com/gpu: "1"`** مع المعالج والذاكرة، **`nodeSelector` و`tolerations`** لعزل عقد `GPU`، مجسات **`startupProbe` + `readinessProbe` (`/readyz`) + `livenessProbe` (`/healthz`)**، وحدة تخزين ذاكرة مشتركة **`/dev/shm` (`emptyDir: {medium: Memory}`)** للتواصل بين عمليات الاستدلال (`IPC`)، سياق أمني مشدّد (`runAsNonRoot: true`، `allowPrivilegeEscalation: false`، `readOnlyRootFilesystem: true`، `capabilities.drop: ["ALL"]`)، ومهلة إغلاق `terminationGracePeriodSeconds: 60` مع `preStop`.
   - **`Service` (`ClusterIP`):** توجيه داخلي مستقر بين الحاويات الجاهزة فقط.
   - **`PodDisruptionBudget` (`minAvailable: 1`):** حماية الخدمة من التوقف أثناء صيانة أو ترقية العقد (`Node Drain`).
   - **`HorizontalPodAutoscaler` (`autoscaling/v2`):** توسّع أفقي منضبط (`minReplicas: 2` إلى `maxReplicas: 8`) مع نافذة استقرار `stabilizationWindowSeconds` لمنع التذبذب (`Flapping`).
2. **وحدة `OpenTofu` / `Terraform` نمطية ([`examples/opentofu/`](examples/opentofu/main.tf)):** تعرّف بلغة `HCL` الحقيقية ثلاثة مكونات سحابية أساسية: مخزن نماذج خاص مُصدَر ومشفّر (`aws:kms` + `versioning` + حجب كامل للوصول العام عبر `aws_s3_bucket_public_access_block`)، ودور هوية `OIDC` بأقل صلاحية (`sts:AssumeRoleWithWebIdentity` دون أي مفاتيح ثابتة أو صلاحيات `*`)، ومجموعة عقد `GPU` (`aws_eks_node_group`) بوسم `nvidia.com/gpu:NoSchedule` وحدود تحجيم واضحة.
3. **مدقّق سياسات `Kubernetes` و`OpenTofu` البرمجي ([`examples/k8s_iac_policy_audit.py`](examples/k8s_iac_policy_audit.py)):** يقرأ ملفات `YAML` عبر `PyYAML` وملفات `.tf` ويرفض برمجياً وسوم `:latest`، وغياب حدود `CPU`/`Memory`/`GPU`، والحاويات المتميّزة (`privileged`) أو العاملة بصلاحية `root`، وغياب المجسات أو `/dev/shm`، وغياب `PodDisruptionBudget`، والمخازن غير المشفّرة أو العامة، وسياسات `IAM` المفتوحة (`*`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **أداة البنية كشيفرة (`IaC`)** | **`OpenTofu`** (مفتوحة المصدر بالكامل ومتوافقة مع منظومة `HCL` ومزوّدات `Terraform`) | **`Pulumi`** (بلغة `Python`/`TypeScript`) إذا أراد الفريق توحيد لغة التطبيق والبنية تحت اختبارات `pytest` | التهيئة اليدوية عبر لوحة السحابة (`ClickOps`) أو تخزين ملف الحالة `terraform.tfstate` محلياً داخل `Git` |
| **تخصيص وجدولة عقد `GPU`** | مجموعة عقد مخصصة بوسم `Taint` (`nvidia.com/gpu:NoSchedule`) يقابله `toleration` و`nodeSelector` و`limits: nvidia.com/gpu: "1"` | استخدام **الحاويات بلا خادم مع `GPU`** (`Cloud Run GPU` / `Modal`) للأحمال المتقطعة | السماح لحاويات `CPU` عادية بالهبوط على عقد `GPU` باهظة التكلفة أو إغفال `limits` للبطاقة |
| **تصلّب حاوية الاستدلال (`Pod Hardening`)** | `runAsNonRoot: true` + `readOnlyRootFilesystem: true` + `drop: ["ALL"]` + `emptyDir` لمساري `/dev/shm` و`/tmp` | إضافة `AppArmor`/`SELinux` وفرض السياسات على مستوى العنقود عبر `Kyverno` أو `OPA Gatekeeper` | تشغيل `privileged: true` أو ترك نظام الملفات الجذري قابلاً للكتابة أو استخدام `:latest` |
| **التوافر العالي والتوسع (`HA & HPA`)** | `replicas >= 2` + `maxUnavailable: 0` + `PodDisruptionBudget (minAvailable: 1)` + `HPA autoscaling/v2` | التوسّع المبني على طول طابور الطلبات أو مقاييس `GPU` عبر **`KEDA`** لأحمال الاستدلال الثقيلة | تشغيل نسخة واحدة بلا `PDB` فتسقط الخدمة مع أول تحديث أمني للعقدة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ عنقود `EKS`/`GKE` كاملاً ومجموعة عقد `GPU` دائمة التشغيل مع ملفات `Deployment` و`HPA` و`PDB` إذا كان حمل الاستدلال لا يتجاوز بضعة آلاف من الطلبات يومياً أو يعمل بشكل متقطع (مثل أداة داخلية لعدد `10` موظفين)؛ فعقدة `GPU` واحدة تعمل `24/7` قد تكلّف أكثر من `600$` شهرياً وهي خاملة `95%` من الوقت. في هذه الحالة استخدم منصة `Serverless GPU` تقيس بالثانية (مثل `Modal` أو `Cloud Run GPU`) واحتفظ بوحدة `OpenTofu` لمخزن النماذج وهوية `OIDC` فقط.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    TOFU["OpenTofu HCL Module<br/>main.tf / variables.tf / outputs.tf"] --> S3["Encrypted Private Bucket<br/>KMS + Versioning + Public Block"]
    TOFU --> OIDC["Least-Privilege OIDC Role<br/>Scoped Models Prefix Only"]
    TOFU --> POOL["GPU Node Pool<br/>Taint nvidia.com/gpu:NoSchedule"]
    POOL --> DEP["K8s Deployment (replicas>=2)<br/>GPU Limits + Probes + /dev/shm + Non-Root"]
    DEP --> SVC["ClusterIP Service"]
    DEP --> PDB["PodDisruptionBudget<br/>minAvailable: 1"]
    DEP --> HPA["HPA autoscaling/v2<br/>min: 2 .. max: 8"]
    AUDIT["k8s_iac_policy_audit.py<br/>PyYAML + HCL Guardrails"] -.->|"Blocks Misconfigs in CI"| DEP
    AUDIT -.->|"Blocks Public/Wildcard IaC"| TOFU
```

### المعادلات الحاكمة لتحجيم عقد `GPU` والتوسع التلقائي `HPA`

1. **معادلة حساب النسخ المطلوبة في `HorizontalPodAutoscaler` (`autoscaling/v2`):**
   عند قياس الاستهلاك الحالي $M_{\text{current}}$ مقابل الهدف $M_{\text{target}}$ (مثلاً `70%` للمعالج) مع عدد نسخ حالي $R_{\text{current}}$:

$$R_{\text{desired}} = \operatorname{clip}\!\left(\left\lceil R_{\text{current}} \cdot \frac{M_{\text{current}}}{M_{\text{target}}} \right\rceil,\; R_{\min},\; R_{\max}\right)$$

2. **الحد الأدنى لسعة عقد `GPU` لتحمّل صيانة عقدة واحدة (`N+1 GPU Pool Sizing`):**
   إذا كانت كل نسخة استدلال تستهلك $g_{\text{pod}}$ بطاقة `GPU` وكل عقدة تحتوي $g_{\text{node}}$ بطاقات، فإن عدد العقد المطلوب لضمان بقاء $R_{\text{min}}$ نسخة حية أثناء صيانة عقدة واحدة (`PDB minAvailable >= 1`) هو:

$$N_{\text{nodes}} \ge \left\lceil \frac{R_{\min} \cdot g_{\text{pod}}}{g_{\text{node}}} \right\rceil + 1$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار `PyTorch`/`ONNX` بخطأ `Bus error (SIGBUS)`** | توقف مفاجئ للعمليات المتوازية عند تحميل دفعة كبيرة داخل الحاوية | حجم الذاكرة المشتركة الافتراضي `/dev/shm` في `Kubernetes` هو `64Mi` فقط | إضافة وحدة `emptyDir` بوسيط `medium: Memory` وربطها بمسار `/dev/shm` (`sizeLimit: 2Gi`) |
| **2. توقّف الخدمة أثناء ترقية عقد العنقود** | انقطاع مؤقت `503` كلما أجرت السحابة صيانة لعقدة (`Node Drain`) | غياب مورد `PodDisruptionBudget` أو تشغيل `replicas: 1` | فرض `replicas >= 2` وإضافة `PodDisruptionBudget` بقيمة `minAvailable: 1` |
| **3. تبديد ميزانية `GPU` على حاويات `CPU` عادية** | امتلاء عقد `GPU` بخدمات مساعدة وبقاء حاويات الاستدلال في حالة `Pending` | إنشاء مجموعة عقد `GPU` دون `taint` (`nvidia.com/gpu:NoSchedule`) | تطبيق `taint` في `OpenTofu` ومطابقته مع `tolerations` و`nodeSelector` داخل حاويات الاستدلال فقط |
| **4. تسرّب أوزان النماذج والبيانات من مخزن `S3`** | وصول خارجي غير مصرح به لملفات النماذج أو غياب التشفير | نسيان مورد `aws_s3_bucket_public_access_block` أو تفعيل `public-read` | فرض جميع أعلام الحجب الأربعة (`= true`) وتشفير `aws:kms` وتفعيل `versioning` والتحقق منها في `CI` |
| **5. بقاء الحاوية في حالة `CrashLoopBackOff` مع نظام ملفات للقراءة فقط** | أخطاء `Read-only file system` عند كتابة ملفات مؤقتة من مكتبات بايثون | تفعيل `readOnlyRootFilesystem: true` دون توفير وحدة قابلة للكتابة لمسار `/tmp` | ربط وحدة `emptyDir` معزولة بمسار `/tmp` مع إبقاء بقية نظام الملفات الجذري للقراءة فقط |

---

## التطبيق العملي (`examples/`)

تحتوي [`examples/`](examples/) على ملفات `Kubernetes` و`OpenTofu` الفعلية ومدقّق السياسات القابل للتشغيل محلياً داخل خط `CI`:

```bash
# 1. تشغيل مدقّق سياسات Kubernetes وOpenTofu على الملفات المرجعية
PYTHONDONTWRITEBYTECODE=1 python3 examples/k8s_iac_policy_audit.py

# 2. تشغيل بوابة اختبارات إثبات البناء (14 اختباراً تتحقق من قبول السليم ورفض جميع المخالفات)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_k8s_iac_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية `Kubernetes` لأحمال `GPU` وعزل الموارد (30 دقيقة):** فهم `nvidia.com/gpu` و`Taints`/`Tolerations` ومشكلة `/dev/shm` الافتراضية.
2. **فحص وتعديل [`examples/k8s/ml-serving.yaml`](examples/k8s/ml-serving.yaml) (45 دقيقة):** قراءة المستندات الأربعة (`Deployment`، `Service`، `PDB`، `HPA`) وفحص كل بند في `securityContext` والمجسات.
3. **فحص وحدة [`examples/opentofu/`](examples/opentofu/main.tf) (40 دقيقة):** تتبّع تشفير المخزن، حجب الوصول العام، سياسة `OIDC` المقيّدة، وتهيئة مجموعة عقد `GPU`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال مهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في [`tests/test_k8s_iac_checkpoint.py`](tests/test_k8s_iac_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Kubernetes Docs — Schedule GPUs (`nvidia.com/gpu`)](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) — الدليل الرسمي لطلب وتحديد موارد `GPU` على عقد `Kubernetes`.
- [Kubernetes Docs — Taints and Tolerations](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) — عزل عقد `GPU` عن أحمال `CPU` الاعتيادية.
- [Kubernetes Docs — Pod Disruption Budgets (`PDB`)](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/) — حماية توافر الخدمة أثناء صيانة وتحديث العقد.
- [Kubernetes Docs — Horizontal Pod Autoscaling (`autoscaling/v2`)](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) — المرجع القياسي لمعادلة التوسع التلقائي ونوافذ الاستقرار.
- [Kubernetes Docs — Configure a Security Context](https://kubernetes.io/docs/tasks/configure-pod-container/security-context/) — تطبيق `runAsNonRoot` و`readOnlyRootFilesystem` وإسقاط صلاحيات لينكس `ALL`.
- [OpenTofu Official Documentation — Configuration Language (`HCL`)](https://opentofu.org/docs/language/) — المرجع الرسمي لكتابة وحدات `OpenTofu` (`main.tf` و`variables.tf` و`outputs.tf`).

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — شرح عملي لموارد `Deployment` و`Service` والمجسات وحدود الموارد.
- [freeCodeCamp.org — Certified Kubernetes Administrator (CKA) Prep](https://www.youtube.com/watch?v=Fr9GqFwl6NM) *(EN)* — تعمق تطبيقي في جدولة العقد، `Taints`/`Tolerations`، السياق الأمني، و`PodDisruptionBudget`.

[المحطة السابقة: أساسيات النشر السحابي](../10-cloud-deployment-basics/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: نشر آلي للنموذج عبر CI/CD](../project-cicd-model-deployment/README.md)
