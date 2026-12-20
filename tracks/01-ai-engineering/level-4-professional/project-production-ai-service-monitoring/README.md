[المحطة السابقة: التقييم الإنتاجي والاستجابة للحوادث](../19-production-evaluation-and-incident-response/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

# مشروع التخرج للمستوى المحترف — خدمة ذكاء اصطناعي جاهزة للإنتاج مع المراقبة (`Production-Ready AI Service with Monitoring`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — مشروع التخرج النهائي للمستوى المحترف (`Level 4 Graduation Capstone`) |
| **الوقت الواقعي** | **24 ساعة (`1,440` دقيقة)** (`4 س` تصميم العقود ومخطط `strict: true` والاسترجاع الهجين المعزول + `5 س` طبقات الحماية وتحديد المعدل `RPM/TPM` وقاطع الحمل `503` + `5 س` بوابة المزوّد الاحتياطي وقواطع ميزانية `FinOps` وتتبع `OpenTelemetry` المنقّح + `5 س` كاشف حوادث `SEV1/SEV2` والتراجع الحتمي + `5 س` حاوية `uv` متعددة المراحل وبوابة `CI` واختبارات القبول) |
| **بيئة التشغيل** | حاوية محلية وخادم `FastAPI` (`local_docker` + اختبارات `ASGI` حتمية بدون إنترنت) |
| **المتطلبات السابقة** | جميع محطات المستوى المحترف (`15`، `16`، `17`، `18`، `19`) |
| **الحزم الفعلية** | `fastapi`، `pydantic`، `qdrant-client`، `rank-bm25`، `tiktoken`، `opentelemetry-sdk`، `httpx`، `respx`، `numpy`، `pyyaml` |
| **حزمة البداية والاختبارات** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/ai-prod-ci.reference.yml`](starter/ai-prod-ci.reference.yml) · [`starter/runbook_template.md`](starter/runbook_template.md) · [`tests/test_capstone.py`](tests/test_capstone.py) |
| **الشهادة المقترحة بعد الإنجاز** | [Microsoft AI-300 (MLOps & GenAIOps Engineer) or Cloud Professional](https://learn.microsoft.com/en-us/credentials/certifications/operationalizing-machine-learning-and-generative-ai-solutions/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |

## المشكلة الهندسية ونطاق مشروع التخرج

يمثّل هذا المشروع التتويج النهائي لمسار **هندسة الذكاء الاصطناعي (`01-ai-engineering`)**: تحويل نموذج ذكاء اصطناعي إلى **خدمة إنتاجية متكاملة وقابلة للتشغيل المؤسسي (`Production-Grade AI Service`)** تصمد تحت ضغط التوازي، وتُحبط هجمات الحقن والتسريب، وتحترم حدود الإنفاق لكل مستأجر، وتصدر تتبعاً قياسياً منقّحاً وفق نظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`)، وتكتشف التدهور الإنتاجي آلياً مع تراجع فوري ومُصدّر حالات تراجع `pytest`.

تضم حزمة [`starter/prod_ai_pkg/`](starter/prod_ai_pkg/) تسع وحدات إنتاجية متكاملة فوق نقطة الدخول الخفيفة [`starter/app.py`](starter/app.py):

1. **العقود ومخطط `OpenAI strict: true` العودي (`schemas.py`):** نماذج `Pydantic v2` (`extra="forbid"`) ومولّد مخطط عودي يضمن `additionalProperties: false` وإدراج جميع الخصائص في `required` مع صفر مفاتيح `default`.
2. **الحماية المتعمقة وتنقيح `PDPL` (`security.py`):** حارس حقن مباشر (`HTTP 403`)، وتأطير `Nonce Spotlighting`، وحجر الحقن غير المباشر من التذاكر الخارجية، وحارس مخرجات `DLP` يمنع صور تسريب Markdown ويحجب جميع المفاتيح ذات الشرطات والشرطات السفلية (`sk-`، `sk-proj-`، `sk-ant-`، `sk_`، `ghp_`، `hf_`، `Bearer`) وبيانات الهوية والآيبان والجوال السعودي.
3. **الاسترجاع الهجين المعزول بالصلاحيات (`retriever.py`):** **`QdrantClient(":memory:")`** مع ترشيح مسبق على مستوى قاعدة البيانات (`tenant_id` + `allowed_roles` + `clearance_level`) مدموجاً مع **`BM25Okapi`** المطبّع للعربية عبر `RRF` ومُعيد ترتيب حتمي وبوابة دليل تفرض الامتناع الآمن عند غياب مصدر مصرح به.
4. **تحديد المعدل المزدوج وقاطع الحمل (`rate_limit.py`):** دلو رموز مزدوج `RPM + TPM` عبر `tiktoken` (`HTTP 429` مع `Retry-After`) وقاطع تزامن غير حاجز عبر `asyncio.Semaphore` (`HTTP 503 Load Shedding`) دون أي تأخيرات مصطنعة.
5. **بوابة المزوّد ثنائية الوضع وقواطع `FinOps` (`gateway.py`):** تعمل بوضعين صريحين (`MODE=LIVE_API` عبر `resolve_api_key` و`google.colab.userdata` مقابل `MODE=OFFLINE_VCR_CASSETTE` عبر `respx.MockRouter`) مع تحويل تلقائي للمزوّد الاحتياطي عند فشل المزوّد الأساسي (`503`) وقواطع ميزانية متدرجة لكل مستأجر (`80%` `SOFT_ALERT` -> `90%` `DEGRADE_TO_FAST_MODEL` -> `100%` `HARD_CAP_BLOCK`).
6. **تتبع `OpenTelemetry GenAI` المنقّح (`telemetry.py`):** `TracerProvider` حقيقي بنطاقات متداخلة (`prod_ai.request` -> `prod_ai.retrieve_hybrid`، `gen_ai.chat`، `prod_ai.verify_output`) ومعالج `PIISecretRedactingSpanProcessor` ينقّح كل سمة قبل التصدير إلى `JSONL`.
7. **كاشف حوادث `SEV1/SEV2` والتراجع الحتمي (`incident.py`):** حساب `Google SRE Burn Rate` (`1h/5m @ 14.4x` و`6h/30m @ 6.0x`) ومئينيات `TTFT/E2E p95` عبر `NumPy` مع تراجع تلقائي إلى `last_known_good` وتصدير حالات الفشل إلى اختبارات تراجع `.jsonl` منقّحة تماماً.
8. **خدمة `FastAPI lifespan` والحاوية وبوابة `CI` (`app.py`، `cli.py`، `Dockerfile`، `ai-prod-ci.reference.yml`، `runbook_template.md`):** نقاط النهاية `/health` و`/ready` و`/v1/query` و`/v1/ops/status` و`/v1/ops/evaluate-window` مع حاوية `uv` متعددة المراحل بمستخدم غير جذري (`appuser`) وفحص صحة `HTTP` حقيقي عبر `urllib.request.urlopen`.

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تطبق كامل هذه البنية المكونة من `9` وحدات وحاوية متعددة المراحل وبوابة `CI` ثلاثية الوظائف لبناء نموذج أولي تجريبي (`Weekend Prototype`) لا يتعامل مع بيانات حقيقية أو مستأجرين متعددين؛ في تلك المرحلة يكفي نص برمجي واحد وتقييم أولي سريع. أما فور الانتقال لخدمة موظفين أو عملاء حقيقيين مع متطلبات `SLO` وحوكمة `FinOps` وامتثال `SDAIA / PDPL`، فهذا القالب المعماري هو الحد الأدنى الإنتاجي السليم.

---

## المعمارية الإنتاجية الكاملة

```mermaid
flowchart LR
    CLI["Clients / ASGI / Docker"] --> SHED["Concurrency Semaphore<br/>(503 Load Shedding)"]
    SHED --> RL["Dual RPM + TPM<br/>tiktoken Limiter (429)"]
    RL --> SEC["Direct Injection Guard (403)<br/>+ FinOps Spend-Cap (80/90/100%)"]
    SEC --> RET["Hybrid ACL Retriever<br/>Qdrant Pre-Filter + Arabic BM25 + RRF"]
    RET --> GW["Dual-Mode httpx/respx Gateway<br/>Primary -> Fallback + strict: true"]
    GW --> DLP["Citation Verifier + Output DLP<br/>(PDPL & Hyphenated Secret Scrub)"]
    DLP --> OTEL["OpenTelemetry GenAI Spans<br/>(PIISecretRedactingSpanProcessor)"]
    OTEL --> OPS["/v1/ops/status & Incident Engine<br/>SEV1/SEV2 -> Rollback -> Regression .jsonl"]
```

### بوابات القبول الكمية للمشروع (`Quantitative Release Gates`)

$$\text{SLO}_{\text{avail}} \ge 99.9\%, \qquad \text{TTFT}_{p95} \le 350\text{ ms}, \qquad \text{E2E}_{p95} \le 900\text{ ms}$$

$$\text{CrossTenantLeaks} = 0, \qquad \text{InjectionBypasses} = 0, \qquad \text{OTelPIISecretLeaks} = 0$$

---

## التوصية الإنتاجية الافتراضية (أواخر 2026)

| الطبقة | الخيار الافتراضي في المشروع | سبب الاختيار الهندسي |
| :--- | :--- | :--- |
| **التغليف وبناء الحاوية** | **حاوية `uv` متعددة المراحل + `appuser` + `urllib` `HEALTHCHECK`** | بناء حتمي سريع، صورة تشغيل مصغّرة بدون صلاحيات `root`، وفحص صحة `HTTP` حقيقي على `/health` |
| **الاسترجاع وعزل الصلاحيات** | **`Qdrant` مع ترشيح مسبق + `BM25Okapi` عربي + `RRF`** | يمنع تسريب الوثائق بين المستأجرين داخل المحرك نفسه ويحقق استدعاءً عالياً للنصوص العربية والأكواد |
| **الاعتمادية والتكلفة** | **قاطع حمل `503` + محدد `RPM/TPM 429` + قواطع ميزانية `80/90/100%`** | يفصل حماية البنية التحتية عن حماية الحصص والميزانية ويحول تلقائياً للمزوّد الاحتياطي عند الأعطال |
| **المراقبة والاستجابة** | **`OpenTelemetry SDK` منقّح قبل التصدير + تراجع حتمي + `Runbook`** | يوفر امتثال `PDPL` كامل في السجلات ويقلّص زمن التعافي (`MTTR`) عبر التراجع وتوليد اختبارات التراجع |

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي داخل المشروع |
| :--- | :--- | :--- | :--- |
| **1. فحص صحة وهمي في الحاوية** | تظهر الحاوية `healthy` بينما `uvicorn` متوقف عن استقبال `/health` | استخدام `HEALTHCHECK` يطبع `ok` بدلاً من استدعاء `HTTP` فعلي | فحص `urllib.request.urlopen('http://127.0.0.1:8000/health')` مع التحقق الآلي في `tests/test_capstone.py` |
| **2. تسرّب وثائق عبر المستأجرين أو المستويات** | مستخدم `tenant_jeddah` أو مستوى `clearance=1` يقرأ مستند `POL-RYD-EXEC-04` | تصفية الصلاحيات بعد الاسترجاع أو إغفال شرط `Range(lte=max_clearance)` | فرض `Filter(must=[tenant_id, allowed_roles, clearance_level])` داخل `Qdrant` ومطابقته في `BM25` |
| **3. نفاذ مفاتيح `sk-proj-` في سجلات التتبع** | ظهور مفاتيح ذات شرطات أو رقم جوال `+9665` في ملف `JSONL` | استخدام تعبير نمطي يلتقط `sk_` فقط أو تسجيل النص قبل التنقيح | فرض `PIISecretRedactingSpanProcessor` لتنقيح جميع المفاتيح ذات الشرطات (`sk-` و`sk-proj-` و`sk-ant-` و`ghp_` و`hf_`) قبل التصدير |
| **4. استمرار تدهور إصدار كناري معيب** | بقاء نسبة فشل الاستشهادات عند `50%` بعد النشر دون تدخل سريع | غياب ربط بين نافذة `OpenTelemetry` وقرار التراجع `RollbackDecision` | استدعاء `/v1/ops/evaluate-window?apply_rollback=true` لإرجاع `prompt_version` آلياً لآخر نسخة مستقرة |

---

## التشغيل والتحقق الآلي (`Dual-Mode`)

```bash
# 1. تشغيل فحص عقود Docker/CI وبوابة التقييم الذهبي والفريق الأحمر
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m prod_ai_pkg.cli

# 2. تشغيل حزمة اختبارات قبول مشروع التخرج الكاملة (16 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

---

## معيار التقييم الذاتي وبوابات القبول (`100-Point Rubric`)

| المعيار | الوزن | بوابة التحقق الآلي في `tests/test_capstone.py` |
| :--- | :---: | :--- |
| **المعمارية والعقود والحاويات وبوابة `CI`** | 25% | التحقق من `strict: true` (صفر `default`)، وحاوية `uv` غير الجذرية، و`HEALTHCHECK` حقيقي، و`ai-prod-ci.reference.yml` عبر `PyYAML` |
| **الاعتمادية وتحمل الضغط (`429 / 503 / Failover`)** | 25% | اجتياز اختبارات محدد `RPM/TPM` (`429`)، وقاطع التزامن (`503`)، والتحويل التلقائي من المزوّد الأساسي إلى الاحتياطي |
| **الحوكمة والتكلفة والأمان (`ACL / DLP / FinOps`)** | 25% | صفر تسريب بين المستأجرين ومستويات التصنيف، وحظر الحقن المباشر وحجر غير المباشر، وقاطع الميزانية `80/90/100%` |
| **المراقبة والحوادث ودليل الاستجابة (`OTel / SEV1`)** | 25% | صفر تسريب `PII`/أسرار في نطاقات `OpenTelemetry`، وإطلاق `SEV1` + تراجع تلقائي + تصدير `.jsonl` منقّح + [`starter/runbook_template.md`](starter/runbook_template.md) |

---

## مراجع مفتوحة مرتبطة بالمشروع (متحقق منها حياً — HTTP 200)

- [Microsoft AI-300 (MLOps & GenAIOps Engineer) or Cloud Professional](https://learn.microsoft.com/en-us/credentials/certifications/operationalizing-machine-learning-and-generative-ai-solutions/) — الشهادة المهنية المقترحة لتشغيل ومراقبة وحوكمة أنظمة الذكاء التوليدي في الإنتاج.
- [Astral uv Docs — Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) — الدليل الرسمي لبناء حاويات `uv` متعددة المراحل بسرعة وحتمية عالية.
- [Docker Reference — HEALTHCHECK Instruction](https://docs.docker.com/reference/dockerfile/#healthcheck) — المواصفة الرسمية لفحص صحة الحاويات الإنتاجية عبر طلبات `HTTP` فعلية.
- [OpenTelemetry — GenAI Metrics & Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/) — توحيد تتبع ومؤشرات النماذج اللغوية في بيئة الإنتاج.
- [Google SRE Book — Managing Incidents](https://sre.google/sre-book/managing-incidents/) — معيار هندسة الاستجابة للحوادث وتحديد الأدوار والتعافي السريع.
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — الإطار الوطني السعودي للحوكمة وحماية البيانات الشخصية (`PDPL`).

---

## الخطوة التالية بعد إتمام مسار هندسة الذكاء الاصطناعي (`25/25`)

تهانينا بإتمام **جميع محطات ومشاريع مسار هندسة الذكاء الاصطناعي (`01-ai-engineering`)**! يمكنك الآن متابعة التعمق التخصصي في:
- [**المسار 04 — اللغة والذكاء التوليدي (`NLP & Generative AI`)**](../../../04-nlp-generative-ai/README.md)
- [**المسار 05 — الوكلاء الأذكياء (`Agentic AI`)**](../../../05-agentic-ai/README.md)
- [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md)

[المحطة السابقة: التقييم الإنتاجي والاستجابة للحوادث](../19-production-evaluation-and-incident-response/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [الشهادات](../../../../CERTIFICATIONS.md)
