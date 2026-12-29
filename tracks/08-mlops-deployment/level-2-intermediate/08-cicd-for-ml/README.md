[المحطة السابقة: إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md)

# المحطة 08 — التكامل والتسليم المستمر لتعلّم الآلة (`CI/CD for ML`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الصيغة** | معمل عملي (`Hands-on Lab` · `local_docker`) — خطوط `GitHub Actions` وبوابات تقييم وفحص تشغيل سريع حقيقية دون دفتر سحابي |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` معمارية بوابات `CI/CD` لتعلّم الآلة ومصادقة `OIDC` بلا مفاتيح ثابتة + `45 د` تدقيق سير عمل `GitHub Actions` باستخدام `PyYAML` مع `uv` و`Trivy`/`SBOM` + `40 د` تشغيل بوابة مقارنة النموذج المرشّح مقابل النموذج الحالي في الإنتاج وفحص التشغيل السريع `HTTP` عبر `FastAPI` و`httpx` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 07 — إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `httpx>=0.27`، `pyyaml>=6.0`، `numpy>=1.26` |
| **ملفات العمل** | [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) · [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) · [`assignment.md`](assignment.md) · [`tests/test_ml_cicd_checkpoint.py`](tests/test_ml_cicd_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في هندسة البرمجيات التقليدية يكفي اجتياز اختبارات الوحدات لتأكيد سلامة التغيير؛ أما في أنظمة تعلّم الآلة فالكود قد يعمل دون أي استثناء بينما تتدهور دقة النموذج بصمت أو يتضاعف زمن الاستجابة `p95` أو تنهار نقطة `/v1/predict` داخل الحاوية. يبني هذا المعمل خط `CI/CD` إنتاجياً حقيقياً يعالج أربع ثغرات قاتلة في الخطوط الساذجة:

1. **خطوط `YAML` الصورية والمفاتيح السحابية الثابتة:** استبدال فحص التشغيل السريع بعبارة `echo "Smoke check passed"` أو تخزين `AWS_SECRET_ACCESS_KEY` في إعدادات المستودع يفتح باباً واسعاً للأعطال والاختراق. يفرض [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) أربع مهام مترابطة عبر `needs:` تبدأ بإجراء `astral-sh/setup-uv` مع الذاكرة المخبأة `enable-cache: true` و`ruff` و`pytest`، وتنتهي بمصادقة سحابية بلا مفاتيح ثابتة عبر **`OIDC`** (`permissions: id-token: write`).
2. **غياب المقارنة المرجعية على مجموعة البيانات الذهبية (`Champion vs Challenger Gate`):** تقييم النموذج المرشّح (`Challenger`) مقابل عتبة اعتباطية معزولة قد يسمح بنشر نموذج أضعف من **النموذج الحالي في الإنتاج (`Champion`)**. يدرّب [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) نموذجي `scikit-learn` ويصدرهما إلى `ONNX`، ثم يقيس عبر `onnxruntime` على العينة الذهبية كلاً من `F1` والدقة وزمن الاستجابة الفعلي `p95` وعقد الأبعاد ورتابة المخاطر.
3. **إغفال فحص التشغيل السريع الحقيقي (`Live HTTP Smoke Test`):** اختبار الدالة الداخلية وحده لا يكشف أخطاء تهيئة `FastAPI` أو التحقق من مخطط `Pydantic` أو جاهزية جلسة `onnxruntime`. يشغّل المعمل خدمة `FastAPI` حقيقية بنقاط `/healthz` و`/readyz` و`/v1/predict` ويفحصها عبر `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` (شاملاً قبول الطلب الصالح برمز `200`، ورفض المدخلات المشوهة برمز `422`، وإرجاع `503` عند عدم جاهزية النموذج).
4. **غياب فحص ثغرات الحاوية وقائمة مكونات البرمجيات (`Trivy` & `SBOM`):** يتضمن سير العمل المرجعي بناء حاوية متعددة المراحل يليها فحص ثغرات `CRITICAL`/`HIGH` وإصدار قائمة مكونات برمجية `CycloneDX SBOM` عبر `aquasecurity/trivy-action` قبل السماح بأي نشر إلى بيئة التجربة (`staging`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد خط `CI/CD` لتعلّم الآلة | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إدارة البيئة والذاكرة المخبأة في `CI`** | `astral-sh/setup-uv` مع `enable-cache: true` وأمر `uv sync --frozen` | صورة مشغّل `Runner` مبنية مسبقاً لفرق `GPU` ذات الاعتماديات الثقيلة (`CUDA`) | تشغيل `pip install` بلا ملف قفل أو نسيان إعداد بيئة بايثون في مهمة لاحقة |
| **بوابة تقييم جودة وأداء النموذج** | مقارنة `ONNX` للنموذج المرشّح (`Challenger`) ضد النموذج الحالي في الإنتاج (`Champion`) على عينة ذهبية وميزانية `p95` | تشغيل تقييم إضافي على شرائح حساسة (`Slice-Based Eval`) في مهام ما بعد الدمج للنماذج الكبيرة | قبول النموذج المرشّح بعتبة ثابتة معزولة دون مقارنة بالنموذج الحالي في الإنتاج |
| **فحص التشغيل السريع (`Smoke Test`) وأمن الحاوية** | طلبات `HTTP` حقيقية على `/readyz` و`/v1/predict` + فحص `Trivy` وإصدار `CycloneDX SBOM` | إضافة اختبار حمل خفيف (`k6` / `Locust`) في بيئة `staging` قبل تحويل الزيارات | طباعة `echo "Smoke check passed"` أو تخطي فحص ثغرات الصورة |
| **المصادقة السحابية للنشر** | مصادقة **`OIDC`** مؤقتة (`permissions: id-token: write`) عبر `role-to-assume` | رموز قصيرة العمر من `HashiCorp Vault` في مراكز البيانات الخاصة (`On-Premises`) | حفظ مفاتيح ثابتة طويلة العمر مثل `AWS_SECRET_ACCESS_KEY` أو `GCP_SA_KEY` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُشغّل تدريب نموذج ضخم يستغرق ساعات أو تقييماً على ملايين الصفوف داخل بوابة `pull_request` المتزامنة؛ لأن ذلك يشل سرعة المطورين ويستنزف حصص `GitHub Actions`. اجعل بوابة طلب الدمج سريعة وحتمية (أقل من `5` دقائق: `ruff` + `pytest` + عينة ذهبية مركّزة + فحص التشغيل السريع `HTTP`)، وانقل التدريب الكامل والتقييم الموسّع إلى مسار مجدول أو مشغّل بعد الدمج على عقد `GPU` مخصصة.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    PR["Pull Request / Push"] --> J1["Job 1: setup-uv + ruff + pytest"]
    J1 --> J2["Job 2: ONNX Golden Eval Gate<br/>Challenger vs Champion + p95 SLA"]
    J2 --> J3["Job 3: Multi-Stage Docker + Live /readyz & /v1/predict + Trivy SBOM"]
    J3 -- "main only" --> J4["Job 4: Keyless OIDC Publish (id-token: write)"]
```

### المعادلات الحاكمة لبوابة منع التراجع وميزانية زمن الاستجابة

1. **شرط قبول النموذج المرشّح مقابل النموذج الحالي في الإنتاج (`Non-Regression Floor`):**
   لا يُسمح بترقية النموذج المرشّح $M_{\text{cand}}$ أمام النموذج الحالي في الإنتاج $M_{\text{champ}}$ إلا إذا حقق قيود الجودة والكمون مجتمعةً على العينة الذهبية $\mathcal{D}_{\text{gold}}$:

$$F_1(M_{\text{cand}}) \ge F_1(M_{\text{champ}}) - \delta_{F_1}, \qquad \text{Acc}(M_{\text{cand}}) \ge \text{Acc}(M_{\text{champ}}) - \delta_{\text{acc}}$$

2. **ميزانية الشريحة المئوية الخامسة والتسعين للكمون (`p95 Latency SLA`):**
   بقياس أزمنة الاستدلال الفردية $\{t_1, \dots, t_K\}$ بمللي ثانية عبر `onnxruntime` وترتيبها تصاعدياً $t_{(1)} \le \dots \le t_{(K)}$:

$$t_{p95} = Q_{0.95}\!\left(\{t_k\}_{k=1}^{K}\right) \le \tau_{\text{SLA}}$$

   مع إيقاف خط `CI` فوراً (`Fail-Fast`) عند إخفاق أي شرط قبل الانتقال لفحص التشغيل السريع أو النشر.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فشل صامت لتحليل `YAML` بسبب تحويل `on:` إلى قيمة منطقية** | تخطي فحص المحفزات في سكربت التدقيق رغم وجود `on:` | قاعدة `YAML 1.1` في `PyYAML` تحوّل المفتاح غير المقتبس `on` إلى `True` | قراءة `doc.get("on", doc.get(True))` في مدقق سير العمل والتحقق من `pull_request` |
| **2. عبور حاوية معطلة لبوابة النشر** | نشر صورة تنهار برمز `503` فور وصول أول طلب من العملاء | الاعتماد على أمر صوري مثل `echo "Smoke check passed"` بدلاً من فحص HTTP فعلي | تشغيل الحاوية وطلب `/readyz` و`/v1/predict` عبر `curl -fsS` واختبارها محلياً عبر `httpx.ASGITransport` |
| **3. تسرّب صلاحيات سحابية من سجلات أو فروع `CI`** | استغلال مفتاح ثابت غير منتهي الصلاحية من أحد التغييرات | تخزين `AWS_SECRET_ACCESS_KEY` بدلاً من مصادقة `OIDC` قصيرة الأجل | حظر المفاتيح الثابتة آلياً وفرض `permissions: id-token: write` مع دور مقيد ببيئة `staging` |
| **4. قبول نموذج بطيء رغم تحسن طفيف في `F1`** | ارتفاع زمن الاستجابة في الإنتاج وتجاوز مهلة البوابة `504` | مقارنة `F1` فقط دون قياس زمن الاستدلال `p95` للنسخة المصدرة إلى `ONNX` | قياس `p95_latency_ms` الحقيقي على `onnxruntime` ورفض أي مرشح يتجاوز `max_p95_ms` |
| **5. غياب `setup-uv` في المهام اللاحقة** | فشل `model-eval-gate` بخطأ `command not found` في `GitHub Actions` | افتراض أن البيئة المثبتة في المهمة الأولى تستمر تلقائياً في المهمة الثانية | تكرار `astral-sh/setup-uv` مع `enable-cache: true` في كل مهمة مستقلة تشغّل بايثون |

---

## التطبيق العملي (`examples/`)

تحتوي [`examples/`](examples/) على سير عمل `GitHub Actions` مرجعي مدقق عبر `PyYAML` وأداة سطر أوامر قابلة للتشغيل الكامل محلياً:

```bash
# 1. تشغيل خط بوابات CI الكامل (تدقيق YAML + تقييم ONNX للنموذج المرشّح والراسب + فحص HTTP الحي)
PYTHONDONTWRITEBYTECODE=1 python3 examples/ml_ci_runner.py --mode full

# 2. تشغيل تدقيق ملف GitHub Actions YAML فقط
PYTHONDONTWRITEBYTECODE=1 python3 examples/ml_ci_runner.py --mode workflow

# 3. تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً ومعزولاً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_cicd_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية بوابات `CI/CD` لتعلّم الآلة ومصادقة `OIDC` (30 دقيقة):** فهم تسلسل المهام الأربع ومبدأ أقل صلاحية (`Least Privilege`).
2. **تدقيق [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) عبر `PyYAML` (45 دقيقة):** فحص خطوات `setup-uv` و`ruff` و`pytest` و`curl` و`Trivy`/`SBOM` و`id-token: write`.
3. **تشغيل بوابة التقييم الذهبي وفحص التشغيل السريع الحي [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) (40 دقيقة):** مقارنة النموذج المرشّح السليم والمتدهور ومراقبة الإيقاف الفوري (`Fail-Fast`) وفحص `/readyz` و`/v1/predict`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال مهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في [`tests/test_ml_cicd_checkpoint.py`](tests/test_ml_cicd_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [GitHub Actions Docs — Understanding GitHub Actions](https://docs.github.com/en/actions/get-started/understand-github-actions) — المرجع الرسمي لتصميم سير العمل، والمهام، ومخطط التبعيات `needs:`.
- [GitHub Actions Docs — Security Hardening with OpenID Connect (`OIDC`)](https://docs.github.com/en/actions/concepts/security/openid-connect) — الدليل الرسمي للمصادقة السحابية بلا مفاتيح ثابتة عبر `id-token: write`.
- [uv Guides — Using `uv` in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/) — استخدام `astral-sh/setup-uv` مع الذاكرة المخبأة `enable-cache: true` و`uv sync --frozen`.
- [Trivy Official Documentation — Getting Started & SBOM](https://trivy.dev/latest/docs/getting-started/) — فحص ثغرات صور الحاويات وتوليد قوائم `CycloneDX SBOM`.
- [HTTPX Official Documentation — Async Support & `ASGITransport`](https://www.python-httpx.org/async/) — اختبار نقاط `FastAPI` عبر عميل HTTP غير متزامن داخل اختبارات `CI`.
- [ONNX Runtime Python API Reference](https://onnxruntime.ai/docs/api/python/api_summary.html) — تشغيل جلسات الاستدلال وقياس الكمون والتحقق من عقود المدخلات.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — أتمتة الاختبارات وطلبات الدمج وبوابات `GitHub`.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — دمج بوابات تقييم النماذج وفحص التشغيل السريع داخل خطوط التسليم المستمر.

[المحطة السابقة: إدارة إصدارات البيانات والنماذج](../07-data-and-model-versioning/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: سجل النماذج وخطوط التشغيل](../09-model-registry-and-pipelines/README.md)
