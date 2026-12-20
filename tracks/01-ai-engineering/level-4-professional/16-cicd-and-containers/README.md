[المحطة السابقة: المعمارية وقابلية التوسع](../15-architecture-and-scalability/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاعتمادية واختبارات التحمل](../17-reliability-and-load-testing/README.md)

# التكامل والتسليم المستمر والحاويات (`CI/CD & Containers`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/16-cicd-and-containers/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **120 دقيقة** (`20 د` نطاق CI لتطبيقات AI مقابل MLOps + `40 د` بناء Dockerfile متعدد المراحل عبر `uv` + `25 د` بوابة التقييم وفحص الأسرار وGitHub Actions + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | المعمارية وقابلية التوسع (`15`) |
| **بيئة التشغيل** | `local_docker` (تطبيقات ASGI وCI تعمل بالكامل محلياً وفي Colab، وبناء الصورة الفعلية عبر `docker build` محلياً) |
| **الحزم الفعلية** | `fastapi`، `pydantic`، `httpx`، `pyyaml`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/Dockerfile`](examples/Dockerfile) · [`examples/.dockerignore`](examples/.dockerignore) · [`examples/app.py`](examples/app.py) · [`examples/pyproject.toml`](examples/pyproject.toml) · [`examples/ai-eval-ci.reference.yml`](examples/ai-eval-ci.reference.yml) · [`examples/ci_gate_check.py`](examples/ci_gate_check.py) · [`examples/fixtures/eval_gate_runs.json`](examples/fixtures/eval_gate_runs.json) · [`assignment.md`](assignment.md) · [`tests/test_cicd_checkpoint.py`](tests/test_cicd_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في تطبيقات الذكاء الاصطناعي التوليدي، لا يكفي نجاح اختبارات الوحدات التقليدية؛ فتعديل جملة واحدة في موجه النظام (`System Prompt`) أو تغيير نموذج التضمين قد يحافظ على نجاح المسارات البرمجية (`HTTP 200`) بينما يُسقط دقة الاستشهادات `10%` أو يرفع كمون `p95` فوق الميزانية. وعلى صعيد الحاويات، يؤدي حزم تطبيقات بايثون بصور ضخمة غير مثبّتة (`python:latest`) وتشغيلها بصلاحيات `root` أو بفحص صحة وهمي (`print('ok')`) إلى ثغرات أمنية وتأخير في كشف تعطل الخدمة.

### تمييز النطاق بوضوح: `AI Application Eval CI` مقابل `Track 08 MLOps`

تركّز هذه المحطة تحديداً على **التكامل المستمر لتطبيقات الذكاء الاصطناعي وحاويات `uv` (`AI Application Eval CI & uv Containerization`)**: تغليف خدمة `FastAPI` في حاوية خفيفة متعدّدة المراحل، وتقييد كل طلب دمج (`Pull Request`) ببوابة انحدار جودة الأوامر والاسترجاع (`Golden-Set Eval Gate`) وفحص الأسرار. أما **خطوط تدريب النماذج وإدارة أوزانها ومجموعات بيانات التدريب (`DVC`، `MLflow Model Registry`، وخوادم `GPU` مثل `vLLM`/`Triton`)** فتقع في نطاق [المسار 08 — النشر وعمليات التعلّم الآلي (`08-mlops-deployment`)](../../../08-mlops-deployment/README.md).

تبني هذه المحطة حزمة تسليم إنتاجية متكاملة من خمس ركائز:
1. **ملف [`examples/Dockerfile`](examples/Dockerfile) متعدد المراحل بمدير `uv`:** مرحلة بناء (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`) تنفّذ `uv sync --frozen --no-dev --no-install-project` قبل نسخ الكود لاستثمار الذاكرة المخبّأة للطبقات، ثم مرحلة تشغيل نحيفة (`python:3.12.9-slim-bookworm`) بمستخدم غير جذري (`appuser`) و`PYTHONUNBUFFERED=1` وفحص صحة حقيقي (`HEALTHCHECK`) يستعلم نقطة `/health` عبر `urllib.request.urlopen`.
2. **ملف [`examples/.dockerignore`](examples/.dockerignore) محكم:** يستبعد `.git` و`.venv` و`.env` و`.env.*` و`__pycache__` و`tests` و`*.ipynb` و`_forensic_audit` حتى لا تتسرب أي أسرار أو ملفات تطوير داخل سياق البناء (`Build Context`).
3. **نقطة دخول `FastAPI` حقيقية ([`examples/app.py`](examples/app.py) + [`examples/pyproject.toml`](examples/pyproject.toml)):** تفصل بوضوح بين فحص الحياة (`GET /health`) وفحص الجاهزية (`GET /ready`) ونقطة الاستدلال (`POST /v1/infer`) مع ترويسة `X-Prompt-Version`.
4. **مسار `GitHub Actions` متعدد المراحل ([`examples/ai-eval-ci.reference.yml`](examples/ai-eval-ci.reference.yml)):** يتدرّج عبر ثلاث مهام مترابطة (`lint-and-secrets` ثم `eval-regression-gate` ثم `docker-build-smoke`) ويُتحقّق من صحته برمجياً باستخدام `PyYAML`.
5. **أداة بوابة الإطلاق البرمجية ([`examples/ci_gate_check.py`](examples/ci_gate_check.py)):** تفرض حدود دقة المجموعة الذهبية ونسبة الاستشهادات وميزانية `p95`، وتدقّق في `Dockerfile` و`.dockerignore` وملف `CI YAML` وتكشف المفاتيح الشرطية والبادئات الحقيقية (`sk-...`، `sk-proj-...`، `sk-ant-...`، `ghp_...`، `hf_...`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تحزيم بايثون داخل الحاوية** | **بناء متعدد المراحل عبر `Astral uv`** (`uv sync --frozen --no-dev`) | `pip` مع ملف متطلبات مقفول بالبصمات (`--require-hashes`) في المؤسسات التي تقصر الأدوات على `pip` | تثبيت حزم غير مقفولة عبر `pip install` داخل مرحلة واحدة وترك أدوات البناء في الصورة النهائية |
| **أمن الصورة وفحص الصحة** | **صورة `slim` مثبّتة النسخة + `USER appuser` + `HEALTHCHECK` حقيقي عبر `/health`** | صور `Distroless` / `Chainguard` عند اشتراط صفر أدوات طرفية (`Zero-Shell`) لأعلى امتثال | استخدام `python:latest` أو التشغيل بصلاحيات `root` أو فحص وهمي `python -c "print('ok')"` |
| **بوابة تقييم الذكاء الاصطناعي في `CI`** | **بوابة حتمية سريعة (`Golden-Set` + `ASGI`) على كل `PR`** + تقييم حي ليلي (`Nightly Live Eval`) | تقييم `LLM-as-a-Judge` محجوز لمسارات الدمج إلى `main` عند امتلاك ميزانية مخصصة | استدعاء مزوّد `LLM` خارجي مباشر في كل `commit` عشوائي مما يبطئ `CI` ويجعلها متقلّبة |
| **كشف الأسرار قبل النشر** | **`gitleaks` / `trufflehog` في `CI` + فاحص أنماط شرطية (`sk-proj-`, `sk-ant-`, `ghp_`, `hf_`)** | خطافات `pre-commit` محلية بجانب فحص `GitHub Secret Scanning` | تمرير المفاتيح عبر `ARG`/`ENV` في `Dockerfile` أو الاعتماد على نمط `sk_` الناقص فقط |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تضف بناء حاويات `Docker` متعددة المراحل وبوابات `CI` ثلاثية المهام لدفتر استكشاف بيانات مؤقت (`One-off Exploratory Notebook`) أو أداة سطر أوامر شخصية لا تُنشر كخدمة شبكية؛ لأن صيانة `Dockerfile` وخطوط `GitHub Actions` تبطئ الاستكشاف الأولي دون عائد تشغيلي. انتقل إلى هذه المعمارية فور تحوّل النموذج الأولي إلى خدمة `HTTP` يعتمد عليها فريق أو مستخدمون حقيقيون وتحتاج لإصدارات متكررة وقابلة للتراجع (`Rollback`).

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    PR["Pull Request<br/>Code / Prompt / Dockerfile"] --> J1["Job 1: lint-and-secrets<br/>Ruff + Secret Scan + Dockerfile Audit"]
    J1 --> J2["Job 2: eval-regression-gate<br/>Golden-Set Delta & p95 + ASGI Smoke"]
    J2 --> J3["Job 3: docker-build-smoke<br/>uv Multi-Stage Build + /health & /ready"]
    J3 --> REL["Release Approved<br/>Immutable Image Tag"]
```

### 1. شروط بوابة عدم الانحدار (`AI Eval Regression Gate`)

بفرض خط الأساس الإنتاجي $(A_0, C_0)$ للدقة ونسبة الاستشهادات والمرشّح الجديد $(A_1, C_1, L_{p95})$ ضمن سياسة القبول $(A_{\min}, \Delta_A, C_{\min}, \Delta_C, L_{\max})$، تُجاز النسخة المرشّحة فقط إذا تحقّقت المتباينات الخمس مجتمعةً:

$$A_1 \ge A_{\min}, \qquad A_1 - A_0 \ge -\Delta_A$$

$$C_1 \ge C_{\min}, \qquad C_1 - C_0 \ge -\Delta_C, \qquad L_{p95} \le L_{\max}$$

### 2. كفاءة التخزين المخبّأ لطبقات الحاوية (`Docker Layer Cache Ratio`)

عند فصل طبقة الاعتماديات `COPY pyproject.toml uv.lock*` + `RUN uv sync` عن طبقة الشيفرة `COPY app.py`، ينخفض زمن إعادة البناء من $(T_{\text{deps}} + T_{\text{code}})$ إلى $T_{\text{code}}$ فقط في جميع التعديلات البرمجية التي لا تغيّر `pyproject.toml`:

$$\text{Speedup} = \frac{T_{\text{deps}} + T_{\text{code}}}{T_{\text{code}}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فحص صحة وهمي يخفي تعطل `Uvicorn`** | الحاوية تظهر `healthy` بينما كل طلبات المستخدمين تفشل بخطأ `Connection Refused` | استخدام `HEALTHCHECK CMD python -c "print('ok')"` الذي يفحص بايثون لا الخادم | استعلام `http://127.0.0.1:8000/health` فعلياً عبر `urllib.request.urlopen` داخل `HEALTHCHECK` |
| **2. تسرب `.env` إلى صورة `Docker`** | وجود مفاتيح التطوير داخل طبقات الصورة عند فحصها بأمر `docker history` | غياب `.env` و`.env.*` من `.dockerignore` أو استخدام `COPY . .` العشوائي | تقييد `.dockerignore` ونسخ الملفات المحدّدة فقط في المرحلة النهائية |
| **3. بطء بناء `CI` في كل تعديل بسيط** | استغراق `docker build` عدة دقائق رغم تعديل سطر واحد في `app.py` | نسخ الشيفرة قبل تثبيت الاعتماديات مما يُبطل ذاكرة الطبقات | تنفيذ `COPY pyproject.toml uv.lock*` ثم `uv sync --frozen --no-dev` قبل `COPY app.py` |
| **4. مرور انحدار صامت في الأوامر (`Prompt Regression`)** | اجتياز اختبارات الوحدات مع هبوط دقة الاستشهادات في الإنتاج | غياب بوابة `Eval Regression Gate` تقارن المرشّح بخط الأساس | تفعيل `evaluate_regression_gate()` لإفشال الدمج عند تجاوز حد الانحدار المسموح |
| **5. فشل التمييز بين `/health` و`/ready`** | إرسال حركة مرور إلى حاوية لم تُكمل تحميل فهارسها أو إعداداتها | دمج فحص الحياة والجاهزية في مسار واحد يرجع `200` دائماً | فصل `/health` (حياة العملية) عن `/ready` (جاهزية استقبال الاستدلال `503`/`200`) |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

```bash
# تشغيل بوابة الإطلاق الكاملة (Dockerfile + .dockerignore + YAML + الأسرار + Eval Gate + ASGI Smoke)
PYTHONDONTWRITEBYTECODE=1 python3 examples/ci_gate_check.py --candidate passing_candidate

# اختبار رفض مرشح متراجع في الدقة (يُفترض أن يرجع رمز الخروج 1)
PYTHONDONTWRITEBYTECODE=1 python3 examples/ci_gate_check.py --candidate accuracy_regressed

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_cicd_checkpoint.py
```

### توزيع الوقت المقترح (120 دقيقة)

1. **نطاق CI لتطبيقات الذكاء الاصطناعي مقابل MLOps (20 دقيقة):** فهم مسؤوليات بوابة التقييم والحاويات النحيفة.
2. **بناء ومراجعة `Dockerfile` متعدد المراحل و`.dockerignore` (40 دقيقة):** فحص طبقات `uv` والمستخدم غير الجذري وفحص `/health` الحقيقي.
3. **بوابة التقييم ومسار `GitHub Actions` وفحص الأسرار (25 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) واختبار سيناريوهات الانحدار.
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز جميع اختبارات `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعيارية أساسية
- [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/build/building/best-practices/) — المرجع الرسمي لترتيب الطبقات وعزل الصلاحيات وتقليص حجم الصور.
- [Docker Docs — Multi-Stage Builds](https://docs.docker.com/build/building/multi-stage/) — فصل مرحلة البناء والاعتماديات عن صورة التشغيل النهائية.
- [Astral uv Docs — Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) — الدليل الرسمي لبناء صور بايثون سريعة وحتمية عبر `uv sync --frozen --no-dev`.
- [Docker Reference — HEALTHCHECK Instruction](https://docs.docker.com/reference/dockerfile/#healthcheck) — المواصفة الرسمية لإعداد فحوص الصحة الفعلية داخل الحاويات.
- [GitHub Actions — Building and Testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) — إعداد خطوط الاختبار وبوابات الجودة التلقائية عند كل طلب دمج.

### شروحات مرئية مختارة (YouTube)
- [Fullstack Yazan — Docker من الصفر حتى الاحتراف](https://www.youtube.com/watch?v=LxGKOm313IU) *(عربي)* — *شرح عربي متكامل لبناء صور الحاويات وتشغيل الخدمات الإنتاجية.*
- [freeCodeCamp.org — Docker Tutorial for Beginners (DevOps Course)](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — *تغليف الخدمات داخل Docker ودمجها مع مسارات التسليم المستمر.*

[المحطة السابقة: المعمارية وقابلية التوسع](../15-architecture-and-scalability/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاعتمادية واختبارات التحمل](../17-reliability-and-load-testing/README.md)
