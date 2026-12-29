# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التكامل والتسليم المستمر لتعلّم الآلة (`CI/CD for ML`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتدقيق خط `CI/CD` إنتاجي لتعلّم الآلة يجمع بين سير عمل `GitHub Actions` مدقق عبر `PyYAML` (`setup-uv` + `ruff` + `pytest` + `Trivy`/`SBOM` + `OIDC` بلا مفاتيح ثابتة)، وبوابة تقييم `ONNX` حقيقية تقارن النموذج المرشّح (`Challenger`) بالنموذج الحالي في الإنتاج (`Champion`)، وفحص تشغيل سريع (`Smoke Test`) حي لنقاط `/readyz` و`/v1/predict` عبر `FastAPI` و`httpx.ASGITransport`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_ml_cicd_checkpoint.py`](tests/test_ml_cicd_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تدقيق سير عمل `GitHub Actions` عبر `PyYAML`** | `4` مهام مترابطة + `setup-uv` + `ruff` + `pytest` + `Trivy` + `OIDC` | التحقق البنيوي والأمني لملف [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) |
| **رفض فحوص التشغيل السريع الصورية والمفاتيح الثابتة** | رفض فوري لأمر `echo "Smoke check passed"` ومفتاح `AWS_SECRET_ACCESS_KEY` | اختبار فشل المدقق عند حقن فحص صوري أو مفتاح سحابي ثابت أو إزالة `id-token: write` |
| **تقييم `ONNX` على العينة الذهبية** | قياس فعلي لمقياس `F1` والدقة وزمن `p95` والرتابة | تشغيل جلسة `onnxruntime` حقيقية على العينة الذهبية والتحقق من العقد العددي |
| **بوابة مقارنة المرشّح بالنموذج الحالي في الإنتاج** | قبول المرشّح السليم وحجب المتدهور أو البطيء | إيقاف فوري (`Fail-Fast`) عند تراجع `F1` أو تجاوز سقف الكمون `p95` |
| **فحص التشغيل السريع الحي (`FastAPI` + `httpx`)** | `/readyz=200`، `/v1/predict=200`، خطأ `422`، عدم الجاهزية `503` | إرسال طلبات `HTTP` حقيقية عبر `httpx.ASGITransport` ضد خدمة `ONNX` |
| **صيغة المعمل العملي (`Hands-on Lab`)** | عدم وجود `notebook.ipynb` واجتياز أوضاع `CLI` | التأكد من عمل [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) في وضعي `workflow` و`full` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة ملف [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) (10 دقائق)
افحص المهام الأربع (`lint-and-unit-tests`، `model-eval-gate`، `container-build-and-smoke`، `oidc-publish-staging`) وتأكد من:
1. تفعيل الذاكرة المخبأة `enable-cache: true` داخل `astral-sh/setup-uv`.
2. حصر صلاحية `id-token: write` داخل مهمة النشر لبيئة `staging` على فرع `main` فقط.

### المهمة 2 — تشغيل بوابات التقييم وفحص التشغيل السريع [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py) (15 دقيقة)
شغّل الأداة في الوضعين `--mode workflow` و`--mode full` ولاحظ كيف يُقبل المرشّح السليم بعد اجتياز البوابات الثلاث بينما يُحجب المرشّح المتدهور فوراً عند البوابة الثانية (`2_regression_gate`) قبل الوصول لفحص التشغيل السريع.

### المهمة 3 — التحقق من بوابة اختبارات إثبات البناء (10 دقائق)
راجع حالات الفشل الأمني في [`tests/test_ml_cicd_checkpoint.py`](tests/test_ml_cicd_checkpoint.py) (حقن `echo` صوري، تسريب `AWS_SECRET_ACCESS_KEY`، خرق `p95`، ورمز `503` عند عدم تحميل الجلسة) ثم شغّل مجموعة الاختبارات كاملةً.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/ml_ci_runner.py --mode full
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_cicd_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 09

- [ ] استيعاب بنية `GitHub Actions` متعددة المهام مع `uv` و`Trivy`/`SBOM` ومصادقة `OIDC` بلا مفاتيح ثابتة.
- [ ] التحقق من مقارنة النموذج المرشّح (`Challenger`) مقابل النموذج الحالي في الإنتاج (`Champion`) عبر `onnxruntime`.
- [ ] التحقق من فحص التشغيل السريع الحي على `/readyz` و`/v1/predict` عبر `FastAPI` و`httpx.ASGITransport`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_ml_cicd_checkpoint.py`](tests/test_ml_cicd_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
