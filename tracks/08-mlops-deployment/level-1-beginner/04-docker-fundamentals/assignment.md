# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أساسيات الحاويات Docker (`Docker Fundamentals`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتدقيق حاوية `uv` متعددة المراحل على `python:3.12-slim-bookworm` (`glibc`) بمستخدم غير جذري `10001:10001` وصيغة `exec` لتعليمة `CMD` وفحص `HEALTHCHECK` حقيقي على `/readyz` وملف `.dockerignore` صارم، مع التحقق الحي من خدمة `FastAPI` المرفقة عبر `httpx.ASGITransport`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_docker_lab_checkpoint.py`](tests/test_docker_lab_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **بناء متعدد المراحل باستخدام `uv` و`BuildKit`** | `0` مخالفات في [`examples/Dockerfile`](examples/Dockerfile) | استخدام `ghcr.io/astral-sh/uv` + `uv sync --frozen --no-dev` + `--mount=type=cache` + `COPY --from=builder` |
| **صورة تشغيل `glibc` (`-slim`) ورفض `:latest` و`-alpine`** | كشف فوري في `lint_dockerfile()` | اجتياز `python:3.12-slim-bookworm` ورفض `:latest` والتحذير من `musl` في `-alpine` |
| **مستخدم غير جذري و`exec`-form `CMD`** | `USER 10001:10001` + `CMD [...]` | رفض `USER root` وغياب `USER` ورفض `CMD` بصيغة الصدفة التي تحجب `SIGTERM` |
| **فحص صحة HTTP حقيقي ورفض الفحص الصوري** | فحص `/readyz` عبر `urllib.request.urlopen` | رفض `print('ok')` أو `true` وقبول فحص HTTP حقيقي على `/readyz` فقط |
| **نظافة `.dockerignore` ومنع الأسرار** | `0` أسرار في `ENV`/`ARG` + استبعاد كامل | رفض `API_KEY`/`SECRET`/`PASSWORD` والتأكد من استبعاد `.git` و`.venv` و`.env` و`__pycache__` |
| **اختبار خدمة `FastAPI` المرفقة (`examples/app.py`)** | `200` للجاهزية والاستدلال و`503`/`422` للأعطال | فحص `/healthz` و`/readyz` و`/v1/predict` عبر `httpx.ASGITransport` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة ملف [`examples/Dockerfile`](examples/Dockerfile) و[`examples/.dockerignore`](examples/.dockerignore) (10 دقائق)
افحص كل مرحلة في `Dockerfile` وتحقق من:
1. نسخ `pyproject.toml` و`uv.lock` قبل `uv sync`، ثم نسخ `app.py` في مرحلة التشغيل للحفاظ على ذاكرة الطبقات.
2. استخدام `USER 10001:10001` ومصفوفة `CMD ["uvicorn", ...]` لضمان وصول إشارة `SIGTERM` مباشرةً إلى عملية `PID 1`.

### المهمة 2 — التحقق من مدقق الأمان [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) (15 دقيقة)
شغّل `examples/dockerfile_linter.py` واختبر رفض المدقق لكل مخالفة أمنية أو معمارية:
1. صورة `:latest` أو `-alpine`.
2. فحص صحة صوري (`python -c "print('ok')"`).
3. `CMD` بصيغة نصية أو `USER root` أو سر مضمّن في `ENV API_KEY=...`.

### المهمة 3 — اختبار خدمة [`examples/app.py`](examples/app.py) وبوابة `pytest` (10 دقائق)
تحقق من استجابة `/healthz` و`/readyz` (بما في ذلك `503` عند `ready=False`) و`/v1/predict` (بما في ذلك `422` عند تمرير حقل إضافي أو طول خاطئ)، ثم شغّل بوابة الاختبارات الكاملة.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/dockerfile_linter.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_docker_lab_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 05

- [ ] استيعاب سبب تفضيل `python:3.12-slim-bookworm` (`glibc`) على `-alpine` (`musl`) لخدمات ML.
- [ ] التحقق من بناء `uv` متعدد المراحل وذاكرة `BuildKit` وترتيب الطبقات والمستخدم غير الجذري `10001`.
- [ ] التحقق من صيغة `exec` لتعليمة `CMD` وفحص `HEALTHCHECK` الحقيقي على `/readyz`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_docker_lab_checkpoint.py`](tests/test_docker_lab_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
