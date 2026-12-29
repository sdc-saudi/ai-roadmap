[المحطة السابقة: سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: البنية كشيفرة وKubernetes لتعلّم الآلة](../10b-iac-and-kubernetes-for-ml/README.md)

# المحطة 10 — أساسيات النشر السحابي والتسليم التدريجي (`Cloud Deployment & Progressive Delivery`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/10-cloud-deployment-basics/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + موجّه تسليم تدريجي حقيقي عبر `FastAPI` و`httpx.ASGITransport` |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` مفاضلات الاستضافة السحابية في أواخر 2026: الحاويات بلا خادم مقابل `Kubernetes` المدارة + `40 د` بوابات مجسات الإقلاع والجاهزية وتصريف الطلبات الجارية دون إسقاط طلب واحد + `50 د` تنفيذ استراتيجيات `Blue/Green` و`Rolling Update` و`Shadow` و`Canary` مع تراجع آلي عند خرق `SLO` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 09 — سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `numpy>=1.26`، `prometheus-client>=0.21` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) · [`assignment.md`](assignment.md) · [`tests/test_progressive_delivery_checkpoint.py`](tests/test_progressive_delivery_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

ترقية نموذج في سجل `MLflow` إلى `@champion` لا تعني أن الاستبدال السحابي للخدمة آمن تلقائياً؛ فالاستبدال المباشر لحاوية واحدة أو تحويل `100%` من الزيارات دفعةً واحدةً إلى نسخة غير جاهزة يتسبب في أخطاء `503`، وتجمّد الطلبات أثناء تحميل الأوزان، وتسرّب أعطال النموذج الجديد إلى جميع المستخدمين قبل اكتشافها.

يبني [`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) موجّه تسليم تدريجي حقيقي (`Progressive Delivery Router`) يعمل فوق نسخ `FastAPI` حية (`v1` و`v2`) عبر `httpx.AsyncClient(transport=httpx.ASGITransport(...))` بدلاً من المحاكاة النصية الوهمية، ويفرض أربع آليات إنتاجية مترابطة:

1. **الفصل الصارم بين مجسات الإقلاع والجاهزية والحياة (`startupProbe` / `readinessProbe` / `livenessProbe`):** يتحقق الموجّه من `/startupz` و`/readyz` و`/healthz` قبل السماح بأي طلب واحد بالوصول إلى النسخة الجديدة، ما يضمن `unready_rejections == 0` في التشغيل السليم.
2. **التصريف السلس للطلبات الجارية (`Graceful In-Flight Draining`):** عند تبديل الزيارات أو إنهاء نسخة قديمة في **التحديث التدريجي (`Rolling Update`)** أو **`Blue/Green`**، تتحول النسخة المغادرة إلى حالة التصريف فتعيد `/readyz == 503` فوراً لإيقاف الزيارات الجديدة، بينما تُنهي جميع الطلبات الجارية بنجاح (`dropped_requests == 0`).
3. **الإطلاق الظلي (`Shadow / Dark-Launch`) قبل التعرض التدريجي (`Weighted Canary`):** تُنسخ الطلبات الحقيقية إلى النسخة المرشحة `v2` في الخلفية لقياس التباين في درجات التنبؤ ومعدل أخطاء الظل دون أن يرى المستخدمون أي رد من `v2`، ثم تنتقل الزيارات تدريجياً (`10% -> 25% -> 50% -> 100%`).
4. **التحليل الإحصائي لمعدل الأخطاء والكمون `p95` مع التراجع الآلي (`SLO Auto-Rollback`):** يحسب الموجّه عند كل مرحلة معدل الخطأ والحد الأعلى لفاصل الثقة (`Wilson Upper Bound`) وزمن الاستجابة الفعلي عبر `numpy.percentile(..., 95)`، ويسجل مقاييس كل نسخة داخل `prometheus_client.CollectorRegistry` معزول على `/metrics`، ليتراجع آلياً إلى `100%` على `v1` عند أي خرق.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد النشر السحابي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **منصة التشغيل السحابية** | **الحاويات بلا خادم مع دعم `GPU`** (`Cloud Run`، `Modal`، `AWS App Runner`) لفرق صغيرة أو زيارات متقطعة | **`Kubernetes` المدارة** (`EKS`/`GKE`/`AKS`) مع `Argo Rollouts` عند حاجة لحركة مرور عالية ثابتة أو تعدد خدمات معقد | إدارة عنقود `Kubernetes` كامل مبكراً لخدمة استدلال واحدة بزيارات منخفضة |
| **استراتيجية الإطلاق للنماذج** | **إطلاق ظلي (`Shadow`)** متبوعاً بإطلاق كناري متدرج (`Canary 10% -> 50% -> 100%`) محكوم بمقاييس `SLO` | **`Blue/Green`** عند الحاجة لتبديل ذري سريع مع توفر ضعف السعة مؤقتاً، أو **التحديث التدريجي (`Rolling Update`)** للتحديثات الروتينية الآمنة | إيقاف جميع النسخ القديمة قبل جاهزية النسخة الجديدة (`Recreate`) في خدمات حية |
| **حماية الإقلاع والإيقاف** | فصل `/startupz` و`/readyz` و`/healthz` مع تصريف الطلبات الجارية (`preStop` + `SIGTERM`) | إضافة إحماء تلقائي للنموذج (`Warmup`) قبل تفعيل `/readyz` لنماذج `ONNX` و`PyTorch` | ربط `livenessProbe` بتحميل الأوزان الثقيلة مما يسبب دوامة إعادة تشغيل (`CrashLoopBackOff`) |
| **مقاييس المقارنة بين النسخ** | سجل `Prometheus` معزول وموسوم برقم النسخة (`revision="v1"` و`revision="v2"`) لقياس معدل الخطأ و`p95` | تجميع السجلات والمقاييس عبر `OpenTelemetry` عند وجود عشرات النسخ عبر مناطق متعددة | الاعتماد على متوسط زمن الاستجابة (`mean`) وحده وإهمال ذيل التوزيع `p95` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تشغّل عنقود `Kubernetes` مداراً مع `Argo Rollouts` وإطلاق كناري متعدد المراحل إذا كنت تنشر خدمة داخلية واحدة محدودة الزيارات أو وظيفة استدلال دُفعي (`Batch Inference`) غير متزامنة؛ فالكلفة التشغيلية لإدارة العقد وشبكات `Ingress` تفوق الفائدة بكثير. ابدأ بحاوية بلا خادم مثل `Cloud Run` أو `Modal` بتبديل إصدارات مدمج (`Traffic Splitting`)، ولا تنتقل إلى `Kubernetes` إلا عندما تفرض قيود الشبكة الخاصة أو تخصيص عقد `GPU` المستمرة ذلك.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    CLIENT["Live ASGI Requests<br/>httpx.ASGITransport"] --> ROUTER["Progressive Delivery Router"]
    ROUTER -->|"100% Primary"| V1["Stable Revision v1<br/>/startupz /readyz /metrics"]
    ROUTER -.->|"Shadow Mirror (0% User Impact)"| V2["Canary Revision v2<br/>/startupz /readyz /metrics"]
    ROUTER -->|"Weighted 10% -> 25% -> 50% -> 100%"| V2
    V2 --> GATE{"SLO Gate<br/>Error Rate & p95 Latency"}
    GATE -- "Pass" --> PROMOTE["Promote v2 to 100%<br/>Graceful Drain v1"]
    GATE -- "Breach" --> ROLLBACK["Auto-Rollback to 100% v1<br/>Drain v2 (0 Dropped)"]
```

### المعادلات الحاكمة لتحليل الكناري وتقليص نطاق الضرر

1. **نطاق الضرر المحدود في مرحلة الكناري (`Blast Radius`):**
   عند توجيه نسبة $w \in [0, 1]$ من إجمالي الطلبات $N$ إلى النسخة المرشحة ذات معدل الخطأ $e_{\text{cand}}$، يُحصر عدد الطلبات المتأثرة بالعلاقة:

$$N_{\text{impacted}} \approx w \cdot N \cdot e_{\text{cand}}$$

   وفي مرحلة الإطلاق الظلي (`Shadow`) يكون $w = 0$ للمستخدمين، وبالتالي $N_{\text{impacted}} = 0$ حتى لو بلغ $e_{\text{cand}} = 1$.

2. **الحد الأعلى لفاصل ثقة ويلسون لمعدل الخطأ (`Wilson Upper Bound`):**
   لمنع الخداع الإحصائي في العينات الصغيرة (عدد أخطاء $k$ من $n$ طلباً بمعامل ثقة $z = 1.96$ عند `95%` ثقة)، نقيّم معدل الخطأ المشاهد $\hat{p} = k/n$ إلى جانب حده الأعلى:

$$p_{\text{upper}} = \frac{\hat{p} + \frac{z^2}{2n} + z\sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

3. **بوابة القبول المركّبة لكل مرحلة (`Canary Stage SLO Gate`):**
   لا تتقدم المرحلة إلى الوزن التالي إلا إذا تحقق شرطا الأخطاء وزمن الاستجابة المئوي `p95` معاً:

$$\hat{p}_{\text{stage}} \le e_{\max} \quad \land \quad Q_{0.95}\!\left(\{t_i\}_{i=1}^{n}\right) \le \tau_{p95}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. أخطاء `503` مفاجئة أثناء كل نشر جديد** | سقوط مئات الطلبات لمدة `15` ثانية عند استبدال الحاوية | غياب `startupProbe` و`readinessProbe` أو وصول الزيارات قبل انتهاء تحميل أوزان النموذج | حجب الزيارات حتى يعيد `/startupz` و`/readyz` الرمز `200` مع إحماء النموذج قبل التفعيل |
| **2. انقطاع الطلبات الجارية عند الإغلاق** | ارتفاع أخطاء `502 Bad Gateway` لحظة إيقاف النسخة القديمة | إنهاء العملية فورياً قبل إزالة الحاوية من موازن الأحمال وتصريف الطلبات المفتوحة | تفعيل حالة `draining` لإرجاع `/readyz == 503` أولاً ثم انتظار اكتمال الطلبات الجارية |
| **3. تعرّض جميع المستخدمين لنموذج معطوب** | قفزة فورية في أخطاء `500` أو تباين حاد في التوقعات على `100%` من الزيارات | تبديل كامل مباشر دون مرحلة `Shadow` أو تدرج `Canary` محكوم بعتبة أخطاء | تشغيل `Shadow` أولاً (صفر أثر على المستخدم) ثم تدرج `10% -> 25% -> 50% -> 100%` مع تراجع آلي |
| **4. تجاهل تباطؤ الذيل (`Tail Latency`) في الكناري** | شكاوى مستخدمين وتوقف مهلات البوابة رغم بقاء معدل الأخطاء صفراً | مراقبة معدل الخطأ فقط دون قياس `numpy.percentile(..., 95)` لزمن الاستجابة | إضافة شرط `canary_p95_ms <= max_p95_ms` داخل بوابة كل مرحلة كناري |
| **5. دوامة إعادة التشغيل أثناء تحميل الأوزان الكبيرة** | إعادة تشغيل الحاوية كل `30` ثانية قبل إكمال التحميل (`CrashLoopBackOff`) | فحص `livenessProbe` لنفس مسار الجاهزية الثقيل بمهلة أقصر من زمن تحميل النموذج | تخصيص `startupProbe` بمهلة كافية لتحميل الأوزان، وإبقاء `/healthz` خفيفاً يفحص حيوية العملية فقط |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) سبعة سيناريوهات كاملة فوق نسخ `FastAPI` حية عبر `httpx.ASGITransport` دون أي دالة نوم وهمية: نجاح وإجهاض `Blue/Green`، نجاح وإيقاف **التحديث التدريجي (`Rolling Update`)**، نجاح `Shadow + Canary`، والتراجع الآلي عند خرق معدل الأخطاء وعند خرق زمن الاستجابة `p95`.

```bash
# 1. تشغيل جميع سيناريوهات التسليم التدريجي محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/cloud_deploy_sim.py

# 2. تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً ومعزولاً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_progressive_delivery_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **مفاضلات النشر السحابي في أواخر 2026 (25 دقيقة):** مقارنة الحاويات بلا خادم (`Cloud Run`/`Modal`) مع `Kubernetes` المدارة وتحديد متى يكفي كل خيار.
2. **بوابات المجسات وتصريف الطلبات في [`notebook.ipynb`](notebook.ipynb) (40 دقيقة):** تجربة `/startupz` و`/readyz` و`/healthz` وملاحظة `Blue/Green` و**التحديث التدريجي (`Rolling Update`)** بصفر طلبات مفقودة.
3. **الإطلاق الظلي (`Shadow`) والكناري (`Canary`) ومقاييس `Prometheus` (50 دقيقة):** فحص تباين درجات الظل وتشغيل التراجع الآلي عند ارتفاع الأخطاء أو الكمون `p95`، ثم قراءة مقاييس `/metrics` المعزولة لكل نسخة.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Kubernetes Docs — Deployments & Rolling Updates](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) — المرجع الرسمي لاستراتيجيات التحديث التدريجي (`maxUnavailable` و`maxSurge`) والتراجع الآمن.
- [Kubernetes Docs — Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/) — الدليل القياسي لفصل مجسات الإقلاع والجاهزية والحياة.
- [Google Cloud Docs — What Is Cloud Run](https://cloud.google.com/run/docs/overview/what-is-cloud-run) — مرجع الحاويات بلا خادم وتقسيم الزيارات المدمج بين الإصدارات.
- [Argo Rollouts — Progressive Delivery for Kubernetes](https://argoproj.github.io/rollouts/) — المرجع العملي لإطلاق `Blue/Green` و`Canary` المحكوم بالمقاييس.
- [Martin Fowler — Canary Release](https://martinfowler.com/bliki/CanaryRelease.html) — التأصيل الهندسي لتقليص نطاق الضرر عبر الإطلاق المتدرج.
- [HTTPX Official Documentation — Async Support & `ASGITransport`](https://www.python-httpx.org/async/) — اختبار خدمات `FastAPI` غير المتزامنة حياً داخل خط التسليم.
- [Prometheus Python Client Documentation](https://prometheus.github.io/client_python/) — عزل سجلات `CollectorRegistry` وتصدير مقاييس الكمون والأخطاء لكل نسخة.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — أساسيات نشر الحاويات وإدارة الفحوصات الصحية وتحديث النسخ على السحابة.
- [freeCodeCamp.org — Docker Tutorial for Beginners](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — بناء الحاويات وتشغيل الخدمات المعزولة تمهيداً للنشر السحابي.

[المحطة السابقة: سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: البنية كشيفرة وKubernetes لتعلّم الآلة](../10b-iac-and-kubernetes-for-ml/README.md)
