# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | إشارات لينكس وتغليف `uv` وحزم بايثون (`Linux Signals and uv Packaging`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من أدوات تشخيص لينكس الفعلية، ومتحكم الإيقاف الرشيق لإشارة `SIGTERM`، ومدقق `pyproject.toml` (`hatchling` و`PEP 735` وفهارس `uv`)، وفاحص سلامة القفل ببصمة `SHA-256`، ومحلل قيود `PEP 440` مقابل `SemVer`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_linux_uv_checkpoint.py`](tests/test_linux_uv_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تشخيص القرص والبيئة والمنافذ** | قراءة OS فعلية + `0` أسرار مسرّبة | قياس `shutil.disk_usage`، حجب مفاتيح `KEY`/`SECRET`/`TOKEN`، وكشف تعارض منفذ مربوط فعلياً |
| **تشغيل `subprocess` وتدقيق `Bash`** | التقاط رمز الخروج + كشف `\|\| true` | التحقق من رمز خروج `0` وغير الصفري، ورفض غياب `set -euo pipefail` أو إخفاء فشل الأوامر |
| **إشارة `SIGTERM` وتصريف الطلبات** | إشارة `POSIX` حقيقية بلا `time.sleep` | إرسال `os.kill(os.getpid(), signal.SIGTERM)`، رفض الطلبات الجديدة، وتصريف الطلب الجاري نظيفاً |
| **تدقيق `pyproject.toml` (`tomllib`)** | اجتياز العينة + كشف المخالفات | فحص `hatchling.build`، مجموعات `PEP 735`، فهارس `uv` لعجلات `CPU/CUDA`، ومنع تسرب `pytest` للتشغيل |
| **سلامة بصمات القفل (`SHA-256`)** | مطابقة كاملة + كشف التعديل والحذف | التحقق من [`examples/sample_service/uv_lock_manifest.json`](examples/sample_service/uv_lock_manifest.json) وكشف أي تعديل بايت واحد |
| **تحليل `PEP 440` مقابل `SemVer`** | دعم `rc1` و`post1` و`dev0` و`1!2.0` | إثبات تفوق الحقبة `1!2.0.0 > 2026.1.0` وتمييز الصيغ غير المتوافقة مع `SemVer 2.0` الصارم |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تدقيق تشخيص نظام التشغيل وإشارة `SIGTERM` (10 دقائق)
افحص دوال [`examples/linux_uv_ops.py`](examples/linux_uv_ops.py) وتحقق عملياً من:
1. أن `inspect_env_safely()` يحجب جميع المتغيرات الحساسة (`KEY` و`SECRET` و`TOKEN` و`PASSWORD`) ويعيد قائمة بالمفاتيح المفقودة.
2. أن `GracefulShutdownController.install_posix_handlers()` يستعيد معالج `SIGTERM` الأصلي تلقائياً عند الخروج من كتلة `with`، وأن `track_request()` يرفع `ServiceDrainingError` لأي طلب جديد بعد الإشارة.

### المهمة 2 — التحقق من `pyproject.toml` وبصمات `SHA-256` (10 دقائق)
افتح [`examples/sample_service/pyproject.toml`](examples/sample_service/pyproject.toml) و[`examples/sample_service/uv_lock_manifest.json`](examples/sample_service/uv_lock_manifest.json) وتأكد من:
1. وجود `hatchling.build` في `[build-system]` ومجموعتي `dev` و`ci` داخل `[dependency-groups]` (`PEP 735`).
2. تعريف فهارس `pytorch-cpu` و`pytorch-cu124` بخاصية `explicit = true` داخل `[[tool.uv.index]]`.
3. تطابق بصمات `SHA-256` الحية مع ملف القفل، ورصد أي تلاعب فوري عند نسخ المجلد إلى مسار مؤقت وتعديل حرف واحد.

### المهمة 3 — اختبار حالات `PEP 440` الحدية وبوابة `pytest` (10 دقائق)
شغّل اختبارات `PEP 440` وتحقق من أن `evaluate_pep440_constraint()` يميز الإصدارات التي يرفضها `SemVer` الصارم (`1!2.0.0`، `1.20.1.post1`، `2.0.0rc1`، `2.1.0.dev0`)، ثم شغّل بوابة الاختبارات الكاملة.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/linux_uv_ops.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_linux_uv_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 03

- [ ] استيعاب مسار معالجة `SIGTERM` وتصريف الطلبات الجارية قبل مهلة `SIGKILL`.
- [ ] التحقق من فصل اعتماديات التشغيل عن `[dependency-groups]` (`PEP 735`) وتثبيت فهارس `uv`.
- [ ] استيعاب فروق `PEP 440` (`rc1` و`post1` و`dev0` والحقب `1!`) عن معيار `SemVer 2.0`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_linux_uv_checkpoint.py`](tests/test_linux_uv_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
