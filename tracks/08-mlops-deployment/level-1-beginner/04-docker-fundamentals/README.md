[المحطة السابقة: تقديم النماذج عبر REST وFastAPI](../03-rest-serving-and-fastapi/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاختبارات وقابلية التكرار](../05-testing-and-reproducibility/README.md)

# المحطة 04 — أساسيات الحاويات Docker وبناء صور `uv` متعددة المراحل (`Docker Fundamentals`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المبتدئ (`Beginner`) |
| **الصيغة** | معمل عملي (`Hands-on Lab` · `local_docker`) — حاويات حقيقية على القرص دون دفتر سحابي |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` معمارية البناء متعدد المراحل باستخدام `uv` وفروق `glibc` ضد `musl` + `40 د` قراءة وتشغيل `Dockerfile` و`.dockerignore` وتطبيق `FastAPI` + `45 د` بناء وتدقيق قواعد الأمان و`HEALTHCHECK` و`SIGTERM` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 03 — تقديم النماذج عبر REST وFastAPI](../03-rest-serving-and-fastapi/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `pytest>=8.0` |
| **ملفات العمل** | [`examples/Dockerfile`](examples/Dockerfile) · [`examples/.dockerignore`](examples/.dockerignore) · [`examples/pyproject.toml`](examples/pyproject.toml) · [`examples/app.py`](examples/app.py) · [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) · [`assignment.md`](assignment.md) · [`tests/test_docker_lab_checkpoint.py`](tests/test_docker_lab_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تغليف خدمة استدلال داخل حاوية `Docker` لا يعني مجرد كتابة `FROM python:latest` ثم `COPY . .`؛ فهذه الوصفة الساذجة تنتج في الإنتاج خمس كوارث متلاحقة:

1. **تضخم الصورة وكسر ذاكرة الطبقات (`Layer Cache Busting`):** وضع `COPY . .` قبل تثبيت الاعتماديات يجبر `Docker` على إعادة تحميل وتثبيت كامل حزم بايثون عند تعديل سطر واحد في `app.py`، بينما إهمال البناء متعدد المراحل يبقي أدوات البناء وذاكرة التحميل داخل صورة الإنتاج.
2. **فخ صور `Alpine` ومكتبة `musl` في مشاريع تعلّم الآلة (`glibc vs musl`):** صور `python:3.12-alpine` تستخدم `musl libc` بدلاً من `glibc`، فتفشل في تحميل العجلات الثنائية المجهزة مسبقاً (`manylinux` wheels) لحزم مثل `numpy` و`scipy` و`scikit-learn` و`onnxruntime`، وتضطر لتجميعها من المصدر لعشرات الدقائق أو تنهار بأخطاء ربط ديناميكي. لذلك يُعد `python:3.12-slim-bookworm` (`glibc`) المعيار الإنتاجي الموثوق.
3. **تشغيل الحاوية بصلاحيات `root` وحجب `SIGTERM`:** ترك الحاوية تعمل بصلاحيات `UID 0` يوسع أثر أي اختراق أمني، بينما كتابة `CMD uvicorn ...` بصيغة الصدفة (`Shell Form`) تشغل `/bin/sh -c` كعملية `PID 1` فلا تصل إشارة `SIGTERM` إلى خادم `uvicorn` عند الإيقاف.
4. **فحص صحة صوري (`Fake HEALTHCHECK`):** استخدام `python -c "print('ok')"` أو `true` داخل `HEALTHCHECK` يخدع المنسّق بأن الحاوية سليمة حتى لو انهار خادم `uvicorn` أو فشل تحميل النموذج. الفحص الصحيح يطلب `HTTP GET` فعلياً على `/readyz` عبر `urllib.request.urlopen`.

المعمل العملي في `examples/` يقدّم حزمة حاويات إنتاجية حقيقية جاهزة للبناء والتدقيق:

1. **ملف [`examples/Dockerfile`](examples/Dockerfile) متعدد المراحل بأداة `uv`:** يستخدم مرحلة بناء `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` مع ذاكرة تخزين `BuildKit` (`--mount=type=cache,target=/root/.cache/uv`) وأمر `uv sync --frozen --no-dev`، ثم ينسخ `.venv` فقط إلى مرحلة التشغيل `python:3.12-slim-bookworm` تحت مستخدم غير جذري صريح `USER 10001:10001` مع صيغة `exec` لتعليمة `CMD` وفحص `HEALTHCHECK` حقيقي على `/readyz`.
2. **ملف [`examples/.dockerignore`](examples/.dockerignore) وتطبيق [`examples/app.py`](examples/app.py):** يمنع إرسال `.git` و`.venv` و`.env` إلى سياق البناء، ويوفر خدمة `FastAPI` خفيفة بنقاط `/healthz` و`/readyz` و`/v1/predict`.
3. **مدقق أمان وهندسة الحاويات [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py):** يحلل تعليمات `Dockerfile` (مع دعم الأسطر الممتدة `\` )، ويرفض `:latest` و`-alpine` و`USER root` و`CMD` النصية وفحوص الصحة الصورية والأسرار الصلبة، ويختبر نقاط `examples/app.py` عبر `httpx.ASGITransport`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| بُعد بناء الحاويات | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **الصورة الأساسية للتشغيل** | `python:3.12-slim-bookworm` (`glibc`) مع وسم إصدار صريح | `nvidia/cuda:12.4-runtime-ubuntu22.04` عند الحاجة لتشغيل استدلال `GPU` | `python:latest` غير المثبت أو `python:3.12-alpine` (`musl`) لخدمات ML |
| **تثبيت الاعتماديات داخل البناء** | مرحلة `ghcr.io/astral-sh/uv` + `uv sync --frozen --no-dev` + `--mount=type=cache` | `pip wheel` مع `--no-cache-dir` فقط في بيئات تمنع صور `ghcr.io` | تشغيل `pip install` بلا ملف قفل أو نسخ الكود قبل تثبيت الحزم |
| **الصلاحيات والإشارات (`PID 1`)** | مستخدم رقمي غير جذري `USER 10001:10001` + `CMD ["uvicorn", ...]` بصيغة `exec` | إضافة `tini` بصفته `ENTRYPOINT` عند إدارة عمليات فرعية متعددة داخل الحاوية | تشغيل الخدمة بصلاحيات `root` أو كتابة `CMD uvicorn app:app` بصيغة الصدفة |
| **فحص الصحة (`HEALTHCHECK`)** | استدعاء HTTP فعلي على `http://127.0.0.1:8000/readyz` عبر `urllib.request.urlopen` | تعريف `readinessProbe` و`livenessProbe` في `Kubernetes` بدلاً من الاعتماد على `Docker` وحده | فحص صوري مثل `python -c "print('ok')"` لا يتصل بالخادم فعلياً |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُضمّن أوزان نماذج ضخمة (بعدة جيجابايت) مباشرة داخل طبقات صورة `Docker` عبر `COPY weights/`; لأن ذلك يجعل حجم الصورة غير قابل للنقل ويبطئ السحب والتوسع التلقائي في العنقود. في تلك الحالة أبقِ صورة `Docker` خفيفةً تحوي الكود والبيئة فقط، وحمّل الأوزان عند الإقلاع من مخزن كائنات (`S3` / `GCS`) أو وحدة تخزين مشتركة (`ReadOnlyMany PVC`) مع التحقق من بصمة `SHA-256`.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    CTX["Build Context + .dockerignore<br/>Excludes .git · .venv · .env"] --> BLD["Stage 1: uv Builder<br/>COPY pyproject.toml uv.lock<br/>RUN --mount=type=cache uv sync --frozen --no-dev"]
    BLD -- "COPY --from=builder /app/.venv" --> RUN["Stage 2: python:3.12-slim-bookworm<br/>glibc · Non-root USER 10001:10001"]
    APP["COPY app.py"] --> RUN
    RUN --> HC["Real HTTP HEALTHCHECK -> /readyz"]
    RUN --> CMD["Exec CMD uvicorn -> PID 1 SIGTERM Ready"]
```

### المعادلات الحاكمة لحجم الصورة وزمن إعادة البناء

1. **إجمالي حجم الصورة متعددة المراحل مقابل البناء الأحادي (`Image Footprint Model`):**
   بتفكيك حجم صورة التشغيل النهائية إلى مكوناتها الأساسية:

$$S_{\text{total}} = S_{\text{base}} + S_{\text{runtime\_deps}} + \mathbb{I}[\text{single\_stage}] \cdot S_{\text{build\_tools}} + \mathbb{I}[\neg\text{cache\_mount}] \cdot S_{\text{pkg\_cache}} + \mathbb{I}[\neg\text{dockerignore}] \cdot S_{\text{context}}$$

   عند الانتقال من بناء أحادي بلا `.dockerignore` إلى بناء متعدد المراحل باستخدام `uv` و`BuildKit` وصورة `-slim`، تصبح الحدود الثلاثة الأخيرة صفراً تقريباً فينخفض الحجم التقديري من أكثر من `1.4 GB` إلى قرابة `187 MB`.

2. **كفاءة ذاكرة الطبقات عند تعديل كود التطبيق (`Layer Cache Hit Ratio`):**
   إذا تغيّر كود `app.py` فقط دون تغيير `pyproject.toml` أو `uv.lock`، فإن عدد الطبقات المعاد بناؤها ينخفض من $K_{\text{all}}$ إلى الطبقة الأخيرة $K_{\text{app}} = 1$ فقط:

$$\text{CacheSavings} = 1 - \frac{T_{\text{copy\_app}}}{T_{\text{uv\_sync}} + T_{\text{copy\_app}}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فشل بناء حزم ML على `Alpine`** | تجميع `gcc`/`rust` يستغرق `25` دقيقة أو خطأ `musl` أثناء الاستيراد | استخدام `python:3.12-alpine` غير المتوافق مع عجلات `manylinux` (`glibc`) | التحويل إلى `python:3.12-slim-bookworm` وفحص ذلك آلياً في `lint_dockerfile()` |
| **2. إعادة تثبيت الحزم في كل `git commit`** | كل بناء `CI` يستغرق عدة دقائق رغم تعديل سطر واحد في `app.py` | وضع `COPY . .` قبل `uv sync` مما يكسر طبقة الذاكرة المخبأة | نسخ `pyproject.toml` و`uv.lock` أولاً ثم `uv sync` ثم نسخ `app.py` |
| **3. تعليق إيقاف الحاوية `10` ثوانٍ ثم `SIGKILL`** | رسالة `exit code 137` وتوقف مفاجئ للطلبات عند إعادة التشغيل | كتابة `CMD uvicorn ...` بصيغة الصدفة فتبتلع `sh` إشارة `SIGTERM` | استخدام صيغة `exec` المصفوفية `CMD ["uvicorn", "app:app", ...]` |
| **4. بقاء الحاوية المعطلة في وضع `healthy`** | `docker ps` يظهر `healthy` بينما كل طلبات المستخدمين تفشل | وضع `HEALTHCHECK` صوري مثل `python -c "print('ok')"` | استبداله بطلب HTTP فعلي على `http://127.0.0.1:8000/readyz` والتحقق من رمز `200` |
| **5. تسريب `.env` أو مفاتيح في طبقات الصورة** | ظهور `API_KEY` داخل `docker history` أو إرسال `.env` مع سياق البناء | كتابة أسرار في `ENV`/`ARG` أو إهمال `.env` داخل `.dockerignore` | حظر الأسرار في `Dockerfile`، وإضافة `.env` و`.git` و`.venv` إلى `.dockerignore` |

---

## التطبيق العملي (`examples/`)

تحتوي [`examples/`](examples/) على مشروع حاوية كامل قابل للبناء محلياً مع مدقق أمان آلي واختبار حي لنقاط خدمة `FastAPI`:

```bash
# 1. تشغيل مدقق Dockerfile و.dockerignore واختبار companion app.py محلياً (لا يتطلب Docker daemon)
PYTHONDONTWRITEBYTECODE=1 python3 examples/dockerfile_linter.py

# 2. تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_docker_lab_checkpoint.py

# 3. (اختياري محلياً عند توفر Docker مع BuildKit) بناء وتشغيل الصورة فعلياً
DOCKER_BUILDKIT=1 docker build -t sdc-risk-api:1.0.0 examples/
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية `uv` متعددة المراحل وفروق `glibc` و`musl` (30 دقيقة):** دراسة جدول التوصيات ومعادلة الحجم وتبرير اختيار `bookworm-slim`.
2. **تحليل [`examples/Dockerfile`](examples/Dockerfile) و[`examples/.dockerignore`](examples/.dockerignore) و[`examples/app.py`](examples/app.py) (40 دقيقة):** تتبع كل تعليمة من `COPY pyproject.toml` حتى `USER 10001:10001` و`HEALTHCHECK` و`CMD`.
3. **تشغيل مدقق الأمان وكسر القواعد عمداً (45 دقيقة):** تشغيل `dockerfile_linter.py` ومراقبة رفض `:latest` و`-alpine` و`print('ok')` و`USER root` والأسرار.
4. **واجب إثبات البناء (35 دقيقة):** إكمال مهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في [`tests/test_docker_lab_checkpoint.py`](tests/test_docker_lab_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Docker Docs — Best Practices for Writing Dockerfiles](https://docs.docker.com/build/building/best-practices/) — الدليل الرسمي لترتيب الطبقات، تقليص الحجم، وتأمين صور الإنتاج.
- [Docker Docs — Multi-stage Builds](https://docs.docker.com/build/building/multi-stage/) — فصل مرحلة البناء عن صورة التشغيل النهائية.
- [uv Guides — Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/) — الدليل الرسمي لاستخدام صور `ghcr.io/astral-sh/uv` مع `uv sync --frozen --no-dev` وذاكرة `BuildKit`.
- [Docker Docs — Dockerfile Reference (`HEALTHCHECK` & `CMD`)](https://docs.docker.com/reference/dockerfile/) — المرجع القياسي لصيغة `exec` وتوجيه إشارات `SIGTERM` وإعدادات `HEALTHCHECK`.

### شروحات مرئية منتقاة (YouTube)
- [Fullstack Yazan — Docker من الصفر حتى الاحتراف](https://www.youtube.com/watch?v=LxGKOm313IU) *(عربي)* — شرح عربي متسلسل لبناء صور `Docker` وإدارة الحاويات.
- [freeCodeCamp.org — Docker Tutorial for Beginners](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — أفضل ممارسات بناء الحاويات الخفيفة للتشغيل الإنتاجي.
- [Programming with Mosh — Docker Tutorial for Beginners](https://www.youtube.com/watch?v=pTFZFxd4hOI) *(EN)* — شرح عملي متكامل لصور `Docker` وترتيب الطبقات.

[المحطة السابقة: تقديم النماذج عبر REST وFastAPI](../03-rest-serving-and-fastapi/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الاختبارات وقابلية التكرار](../05-testing-and-reproducibility/README.md)
