# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التكامل والتسليم المستمر والحاويات

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء حاوية `uv` متعددة المراحل وآمنة بمستخدم غير جذري وفحص صحة حقيقي عبر `/health`، والتحقق من `.dockerignore` وملف `GitHub Actions YAML`، وفرض بوابة عدم انحدار الدقة والاستشهادات وكمون `p95`، وفحص الأسرار الشرطية والبادئات الحقيقية، واختبار خدمة `FastAPI` عبر `httpx.ASGITransport`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_cicd_checkpoint.py`](tests/test_cicd_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تدقيق `examples/Dockerfile`** | `0` مخالفات | مرحلتان (`builder` + `runtime`)، صور مثبّتة النسخة، `uv sync --frozen --no-dev`، مستخدم `appuser`، `PYTHONUNBUFFERED=1`، و`HEALTHCHECK` يستعلم `/health` عبر `urllib.request.urlopen` |
| **رفض `HEALTHCHECK` الوهمي والصور غير الآمنة** | كشف كامل | التقاط `:latest`، التشغيل الجذري، `print('ok')` الوهمي، والأسرار المدمجة |
| **تغطية `examples/.dockerignore`** | `8/8` استبعادات إلزامية | استبعاد `.git` و`.venv` و`.env` و`.env.*` و`__pycache__` و`tests` و`*.ipynb` و`_forensic_audit` |
| **التحقق من `ai-eval-ci.reference.yml` عبر `PyYAML`** | `3` مهام متسلسلة | التحقق من `lint-and-secrets` -> `eval-regression-gate` -> `docker-build-smoke` وربط `needs` وتفعيل `pull_request` |
| **كشف الأسرار الشرطية والبادئات** | `5/5` أنماط | التقاط `sk-...` و`sk-proj-...` و`sk-ant-...` و`ghp_...` و`hf_...` بدقة |
| **بوابة عدم الانحدار (`Eval Regression Gate`)** | تمرير السليم ومنع الثلاثة | قبول `passing_candidate` وإفشال تراجع الدقة أو الاستشهادات أو تجاوز ميزانية `p95` |
| **فحص خدمة `examples/app.py` عبر `ASGI`** | `/health` و`/ready` و`/v1/infer` | التحقق من استجابات `200` وترويسة `X-Prompt-Version` وإرجاع `503` عند عدم الجاهزية |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `Dockerfile` متعدد المراحل و`.dockerignore` (10 دقائق)
افحص [`examples/Dockerfile`](examples/Dockerfile) و[`examples/.dockerignore`](examples/.dockerignore)، وتأكد من الآتي:
1. تُنسخ ملفات `pyproject.toml` و`uv.lock*` وتُثبّت الاعتماديات عبر `uv sync --frozen --no-dev --no-install-project` قبل `COPY app.py`.
2. تعليمة `HEALTHCHECK` تستعلم `http://127.0.0.1:8000/health` فعلياً عبر `urllib.request.urlopen` وتعيد رمز خروج غير صفري عند الفشل.

### المهمة 2 — التحقق من بوابة التقييم وملف `GitHub Actions` (15 دقيقة)
1. افحص `audit_github_actions_workflow()` و`evaluate_regression_gate()` في [`examples/ci_gate_check.py`](examples/ci_gate_check.py).
2. شغّل CLI على المرشّحين `passing_candidate` و`accuracy_regressed` وتأكد من تغيّر رمز الخروج من `0` إلى `1`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. استدعِ `audit_dockerfile()` على ملف `Dockerfile` تجريبي ينقصه `USER appuser` ويحتوي على مفتاح `sk-ant-api03-leak123456` وتحقق من التقاط المخالفتين.
2. استدعِ `evaluate_regression_gate()` بعتبة `max_p95_latency_ms=400.0` ضد المرشّح `latency_regressed` وتأكد أن `passed is False`.
3. اختبر `create_service_app(ready=False)` عبر `httpx.ASGITransport` وتحقق أن `/health` يعيد `200` بينما `/ready` يعيد `503`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/ci_gate_check.py --candidate passing_candidate
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_cicd_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 17

- [ ] تشغيل [`examples/ci_gate_check.py`](examples/ci_gate_check.py) والتحقق من نجاح جميع تدقيقات الحاوية و`YAML` وبوابة التقييم.
- [ ] اجتياز جميع اختبارات [`tests/test_cicd_checkpoint.py`](tests/test_cicd_checkpoint.py) (`14/14`) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) وفهم الفرق بين `AI App Eval CI` و`Track 08 MLOps`.

[العودة إلى صفحة المحطة](README.md)
