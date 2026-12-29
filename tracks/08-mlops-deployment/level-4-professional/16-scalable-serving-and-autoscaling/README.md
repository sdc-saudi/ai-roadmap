[المحطة السابقة: مشروع نظام مراقبة وتنبيهات انحراف النماذج](../../level-3-advanced/project-monitoring-and-drift-alerts/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md)

# المحطة 16 — التقديم القابل للتوسع والتوسع التلقائي (`Scalable Serving & Autoscaling`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/16-scalable-serving-and-autoscaling/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المحترف (`Professional`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + محرك محاكاة التوسع التلقائي بوجود تأخير التشغيل البارد (`15–60s`)، ووسيط تخفيف الحمل الانتقائي في `FastAPI` (`503 + Retry-After`)، وتدقيق قوالب `Kubernetes HPA` و`KEDA ScaledObject` عبر `PyYAML` |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` لماذا يفشل التوسع المبني على `CPU%` في استدلال `GPU` وتوصية أواخر 2026 + `40 د` نمذجة تأخير التشغيل البارد `Cold Start (15–60s)` ونوافذ تثبيت الصعود والهبوط عبر `GPUAutoscalingController` + `40 د` بناء وسيط تخفيف الحمل الانتقائي (`Load Shedding`) بطابور محدود في `FastAPI` والتحقق منه تحت ضغط متزامن + `45 د` تدقيق ملفات `HPA (autoscaling/v2)` و`KEDA (keda.sh/v1alpha1)` عبر `PyYAML` ومخطط اختبار الضغط `Locust` وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المتقدم — نظام مراقبة وتنبيهات انحراف النماذج](../../level-3-advanced/project-monitoring-and-drift-alerts/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `pyyaml>=6.0`، `numpy>=1.26` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/autoscaling_capacity_sim.py`](examples/autoscaling_capacity_sim.py) · [`examples/k8s/hpa-keda-gpu.yaml`](examples/k8s/hpa-keda-gpu.yaml) · [`examples/locustfile.reference.py`](examples/locustfile.reference.py) · [`assignment.md`](assignment.md) · [`tests/test_autoscaling_checkpoint.py`](tests/test_autoscaling_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

أخطر خطأ يرتكبه مهندسو البنية عند تشغيل خدمات استدلال الذكاء الاصطناعي والنماذج اللغوية على `Kubernetes` هو نسخ قالب `HPA` التقليدي المعتمد على نسبة استهلاك المعالج **`CPU%`**. في استدلال `GPU` تبقى نسبة `CPU` المضيف حول `22%–38%` حتى عندما تصل بطاقة الرسوميات وذاكرة `KV-Cache` إلى التشبّع الكامل ويمتلئ الطابور وتنهار اتفاقية الكمون **`p95 SLO`**. يزداد التحدي تعقيداً بسبب **تأخير التشغيل البارد (`Cold Start`)** الذي يستغرق عادةً `15–60` ثانية لسحب صورة الحاوية وتحميل الأوزان إلى `VRAM` قبل استقبال أول طلب.

يبني [`examples/autoscaling_capacity_sim.py`](examples/autoscaling_capacity_sim.py) و[`examples/k8s/hpa-keda-gpu.yaml`](examples/k8s/hpa-keda-gpu.yaml) **أربع ركائز هندسية حقيقية** لحل هذه المعادلة:

1. **محرك محاكاة التوسع التلقائي وتأخير التشغيل البارد (`GPUAutoscalingController`):** ينمذج بساعة افتراضية حتمية (`VirtualClock` بلا أي `sleep`) موجة حمل من **`16` خطوة (`15s` لكل خطوة)** مع **`cold_start_seconds = 30s`**، حيث تبقى النسخ الجديدة في قائمة `pending_cold_start_replicas` بلا سعة فعلية حتى يكتمل الإقلاع، ويثبت كمياً فشل التوسع المعتمد على `CPU%` (صفر صعود، التزام `SLO < 50%`) أمام التوسع المعتمد على **التزامن الجاري وعمق طابور `KV-Cache` (`concurrency_kv_queue`)** مع نوافذ تثبيت الصعود والهبوط (`Scale-Up / Scale-Down Stabilization Windows`).
2. **وسيط تخفيف الحمل الانتقائي بطابور محدود في `FastAPI` (`create_load_shedding_app`):** يفرض سقفاً صارماً للطلبات الجارية (`asyncio.Semaphore`) وعمق الطابور (`max_queue_depth`) ويعيد فوراً الاستجابة القياسية **`HTTP 503 Service Unavailable`** مع ترويسة **`Retry-After`** للطلبات الزائدة بدلاً من انهيار جميع المستخدمين، مع بقاء مسار `/healthz` مفتوحاً دوماً، والتحقق العملي عبر حركة متزامنة حقيقية فوق `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))`.
3. **قوالب `Kubernetes HPA (autoscaling/v2)` و`KEDA ScaledObject (keda.sh/v1alpha1)` ومدقق `PyYAML` (`audit_autoscaling_manifests`):** ملف [`examples/k8s/hpa-keda-gpu.yaml`](examples/k8s/hpa-keda-gpu.yaml) يجمع `Deployment` مثبت الإصدار (خالي تماماً من وسم `:latest` مع فحوص `startupProbe` و`readinessProbe`) مع `HPA` و`KEDA` المتصلين بمقاييس `Prometheus` لعدد الطلبات الجارية والمنتظرة (`vllm:num_requests_running` و`vllm:num_requests_waiting`) مع `minReplicaCount: 2` ونافذة تثبيت هبوط `180s`.
4. **مخطط اختبار ضغط إنتاجي عبر `Locust` ([`examples/locustfile.reference.py`](examples/locustfile.reference.py)):** يوضح تصميم موجة ارتفاع وهبوط متعددة المراحل (`BurstWaveShape`) تتحقق من استجابات `200` ومن كشف `503 + Retry-After` عند الذروة.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مقياس التوسع لخدمات `GPU/LLM`** | **`KEDA ScaledObject`** متصل عبر **`Prometheus`** بإجمالي الطلبات الجارية والمنتظرة (`vllm:num_requests_running + waiting`) | **`HPA (autoscaling/v2)`** عبر `Prometheus Adapter` عند تفضيل موارد `Kubernetes` القياسية دون مشغّل إضافي | التوسع بالاعتماد على `CPU%` وحده لخدمة مقيدة بذاكرة `GPU` و`KV-Cache` |
| **الحماية من التذبذب والتشغيل البارد** | `minReplicaCount >= 2` للخدمات التفاعلية + نافذة تثبيت صعود `15s` وهبوط `180s–300s` | السماح بقيمة `minReplicaCount: 0` (التصفير) **فقط** لمهام الدفعات غير المتزامنة (`Async Batch`) المقبول فيها انتظار `30–60s` | التصفير (`Scale-to-Zero`) لخدمات المحادثة الحية أو ترك نافذة هبوط أقل من `60s` مما يسبب تذبذباً مستمراً (`Flapping`) |
| **الحماية عند سقف `maxReplicas`** | **تخفيف الحمل الانتقائي (`Load Shedding`)** بطابور محدود يعيد `503 + Retry-After` قبل تضخم الكمون | توجيه الطلبات الفائضة إلى نموذج أصغر أسرع (`Fallback Tier`) أو بوابة سحابية احتياطية | السماح لطابور غير محدود بالنمو حتى تنفد الذاكرة (`OOMKill`) وتنتهي مهلة كل العملاء |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تعتمد على التوسع الأفقي الديناميكي اللحظي (`Reactive Autoscaling`) وحده لامتصاص قفزات حركة فجائية (`10x` في ثانية واحدة مثل بث تلفزيوني مباشر أو إشعار جماعي لمليون مستخدم) عندما يستغرق تشغيل عقدة `GPU` جديدة `45–120` ثانية؛ في هذه السيناريوهات استخدم **التوسع المجدول المسبق (`Scheduled Pre-Warming`)** قبل الحدث مع تفعيل **تخفيف الحمل الانتقائي (`503 + Retry-After`)** لحماية النسخ الجاهزة أثناء الإقلاع.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    BURST["Traffic Burst (RPS)"] --> SHED{"In-Flight + Queue<br/><= Limit?"}
    SHED -- "No (Saturated)" --> R503["HTTP 503 + Retry-After<br/>Load Shedding"]
    SHED -- "Yes" --> MB["Dynamic Micro-Batcher<br/>Ready GPU Replicas"]
    MB --> PROM["Prometheus Metrics<br/>running + waiting"]
    PROM --> KEDA["HPA / KEDA Controller<br/>Stabilization Windows"]
    KEDA --> COLD["Pending Replicas<br/>Cold Start 15-60s"]
    COLD --> MB
```

### المعادلات الحاكمة للتوسع التلقائي ونوافذ التثبيت وحد الطابور

1. **معادلة عدد النسخ المطلوبة المبنية على التزامن وطابور `KV-Cache`:**
   بدلاً من نسبة `CPU%` المضللة، يُحسب عدد النسخ المستهدف $R_{\text{desired}}$ من إجمالي الطلبات الجارية $C_{\text{inflight}}$ وضغط الطابور $Q$ مقسوماً على السعة المستهدفة للنسخة $C_{\text{target}}$ ومحصوراً بين $[R_{\min}, R_{\max}]$:

$$R_{\text{desired}} = \operatorname{clip}\!\left(\left\lceil \frac{C_{\text{inflight}} + \lambda \cdot Q}{C_{\text{target}}} \right\rceil,\; R_{\min},\; R_{\max}\right)$$

2. **حساب السعة الفعلية مع تأخير التشغيل البارد ($T_{\text{cold}} \in [15\text{s}, 60\text{s}]$):**
   أي نسخة مطلوبة عند اللحظة $t_0$ لا تُضاف إلى السعة الجاهزة $R_{\text{ready}}(t)$ إلا بعد اكتمال سحب الصورة وتحميل الأوزان ($t \ge t_0 + T_{\text{cold}}$):

$$R_{\text{ready}}(t) = R_{\text{ready}}(t - \Delta t) + \sum_{k} \mathbb{I}\!\left[t_k^{\text{spawn}} + T_{\text{cold}} \le t\right]$$

3. **قانون ليتل (`Little's Law`) لربط حد الطابور بزمن الانتظار الأقصى:**
   عندما يكون أقصى تزامن للنسخة $C_{\max}$ وعمق الطابور المسموح $Q_{\max}$ ومعدل الإنجاز $\mu$ (طلب/ثانية)، فإن أقصى زمن انتظار مضمون قبل تطبيق تخفيف الحمل الانتقائي (`503`) هو:

$$W_{\max} \le \frac{Q_{\max}}{\mu}, \qquad N_{\text{admitted}} \le C_{\max} + Q_{\max}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عدم توسع `HPA` إطلاقاً أثناء ذروة استدلال `GPU`** | بقاء النسخ عند `minReplicas` مع ارتفاع `p95` فوق `1000ms` | ربط `HPA` بمقياس `CPU%` بينما المعالج المضيف عند `~30%` وبطاقة `GPU` متشبعة | الانتقال إلى مقياس `vllm_num_requests_running` و`vllm_num_requests_waiting` عبر `KEDA` أو `HPA v2` |
| **2. تذبذب النسخ (`Replica Flapping / Thrashing`)** | تشغيل وإطفاء حاويات `GPU` كل دقيقة مع هدر مالي وانهيار الكمون | ضبط `stabilizationWindowSeconds` أو `cooldownPeriod` بأقل من `60s` | فرض نافذة تثبيت هبوط `180s–300s` والتأكد من وجودها عبر `audit_autoscaling_manifests()` |
| **3. خرق `SLO` طوال أول دقيقة من كل ذروة** | ارتفاع حاد في الكمون رغم أن `HPA` أصدر أمر التوسع في الثانية الأولى | إغفال تأخير التشغيل البارد (`15–60s`) لسحب الصورة وتحميل الأوزان | استخدام صور خفيفة مثبتة (`Pinned Tag`)، وتفعيل `startupProbe`، والحفاظ على هامش سعة (`target_inflight` ~ `60%–70%`) |
| **4. سقوط كامل الخدمة (`Cascading Timeout`) عند بلوغ `maxReplicas`** | فشل `100%` من العملاء بانتهاء المهلة وتوقف مسار `/healthz` | غياب حد أقصى للطابور مما يجعل `Kubernetes` يعيد تشغيل الحاوية (`CrashLoopBackOff`) | تفعيل وسيط تخفيف الحمل الانتقائي (`503 + Retry-After`) مع استثناء `/healthz` من التقييد |
| **5. تغير سلوك النسخ الجديدة فجأة أثناء التوسع التلقائي** | نسخة جديدة تبدأ بنسخة مكتبة مكسورة مختلف عن النسخ القائمة | استخدام وسم صورة عائم `:latest` في قالب `Deployment` | تثبيت وسم إصدار صريح أو بصمة `@sha256:` ورفض `:latest` تلقائياً في بوابة `CI` |

---

## التطبيق العملي (`Colab` + محلياً)

يشغّل [`examples/autoscaling_capacity_sim.py`](examples/autoscaling_capacity_sim.py) محاكاة موجة `16` خطوة (`SLO = 180ms`، `cold_start = 30s`) لمقارنة `CPU%` ضد `concurrency_kv_queue`، ثم يختبر وسيط `FastAPI` لتخفيف الحمل الانتقائي تحت ضغط `8` طلبات متزامنة، ويدقق [`examples/k8s/hpa-keda-gpu.yaml`](examples/k8s/hpa-keda-gpu.yaml) عبر `PyYAML`.

```bash
# 1. تشغيل مختبر التوسع التلقائي وتخفيف الحمل وتدقيق K8s/KEDA محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/autoscaling_capacity_sim.py

# 2. تشغيل بوابة إثبات البناء (12 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_autoscaling_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **حدود التوسع المبني على `CPU%` وتوصية أواخر 2026 (25 دقيقة):** استيعاب الفرق بين تشبع `GPU/KV-Cache` واستهلاك `CPU`.
2. **محاكاة التشغيل البارد ونوافذ التثبيت في [`notebook.ipynb`](notebook.ipynb) (40 دقيقة):** مقارنة سلوك `cpu_percent` أمام `concurrency_kv_queue` عبر `16` خطوة.
3. **وسيط تخفيف الحمل الانتقائي (`503 + Retry-After`) وتدقيق `HPA/KEDA` (45 دقيقة):** اختبار الضغط المتزامن عبر `httpx` وفحص قوالب `YAML` و`Locust`.
4. **واجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Kubernetes Official Docs — Horizontal Pod Autoscaling (`autoscaling/v2`)](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) — المرجع القياسي لمعادلة حساب النسخ والمقاييس المخصصة ونوافذ التثبيت.
- [KEDA Official Docs — Scaling Deployments & `ScaledObject`](https://keda.sh/docs/latest/concepts/scaling-deployments/) — التوثيق الرسمي للتوسع الموجه بالأحداث والمقاييس في `Kubernetes`.
- [KEDA Official Docs — Prometheus Scaler](https://keda.sh/docs/latest/scalers/prometheus/) — ربط `KEDA` مباشرةً باستعلامات `PromQL` لقياس الطلبات الجارية والمنتظرة.
- [Google SRE Book — Handling Overload](https://sre.google/sre-book/handling-overload/) — أسس تخفيف الحمل الانتقائي (`Load Shedding`) وحماية الكمون تحت الذروة الفائقة.
- [Locust Official Documentation](https://docs.locust.io/en/stable/) — كتابة اختبارات ضغط موجية (`LoadTestShape`) والتحقق من سلوك التوسع التلقائي.

### شروحات مرئية منتقاة (YouTube)
- [CNCF — KEDA with Prometheus: Scaling Your Kubernetes Application with Custom Metrics](https://www.youtube.com/watch?v=NyaffVfRzLo) *(EN)* — شرح تطبيقي لتجاوز قيود `CPU%` والتوسع عبر مقاييس `Prometheus` المخصصة باستخدام `KEDA`.
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — أساسيات `Deployments` وموازنة الأحمال وفحوص الجاهزية في `Kubernetes`.

[المحطة السابقة: مشروع نظام مراقبة وتنبيهات انحراف النماذج](../../level-3-advanced/project-monitoring-and-drift-alerts/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md)
