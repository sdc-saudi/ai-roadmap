# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | بيئات التطوير المعزولة (`uv` و`.env`)

> **المدة المقترحة:** 20 دقيقة · **المجموعة:** إلزامية (محطة صفر) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء بيئة معزولة حتمية باستخدام `uv` والتحقق برمجياً من سلامة ملف `.env` ومطابقته للقالب مع اجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع الشروط التالية آلياً في [`tests/test_env_checkpoint.py`](tests/test_env_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صحة سكربت التهيئة `setup_project.sh`** | `exit 0` (`bash -n`) | سلامة قواعد Bash، وحماية `set -euo pipefail`، واعتماد مسار `uv` مع `pyproject.toml` و`uv.lock` |
| **مطابقة `.env` للقالب `sample.env.example`** | `ok == True` | قبول ملف `.env` سليم يغطي جميع المفاتيح المعلنة دون أخطاء صياغة |
| **رصد المفاتيح الناقصة والأسطر المشوهة** | `100% detected` | رفض السطور بلا `=`، وأسماء المتغيرات غير الصالحة، والاقتباس غير المغلق، والمسافات غير المقتبسة |
| **رصد القيم النائبة وتسريب الأسرار** | `100% blocked` | رفض `YOUR_API_KEY` و`<your-...>`، ورفض المفاتيح الحية (`sk-...` و`ghp_...` و`hf_...`) في فحص القوالب/CI |
| **سلامة تشغيل CLI (`check_env.py`)** | `exit 0` (`--json`) | إخراج تقرير JSON سليم يعرض إصدار بايثون وعزل البيئة وحالة `uv` وفحص `sample.env.example` |

---

## المهام التطبيقية المطلوبة (20 دقيقة)

### المهمة 1 — تهيئة بيئة معزولة في مجلد مؤقت باستخدام `uv` (8 دقائق)
نفّذ السكربت [`examples/setup_project.sh`](examples/setup_project.sh) داخل مجلد تجريبي معزول في `/tmp` حتى لا تلوّث مجلد المستودع:

```bash
bash examples/setup_project.sh /tmp/sdc-env-lab 3.12
ls -la /tmp/sdc-env-lab
```

تحقق من إنشاء ملف `pyproject.toml` ومجلد `.venv/` وملف القفل `uv.lock` (عند وجود `uv`)، ثم شغّل `examples/check_env.py` عبر بايثون البيئة المعزولة:

```bash
/tmp/sdc-env-lab/.venv/bin/python examples/check_env.py --strict-venv
```

### المهمة 2 — اختبار كشف أخطاء وتسريبات `.env` عملياً (7 دقائق)
1. انسخ القالب [`examples/sample.env.example`](examples/sample.env.example) إلى `/tmp/sdc-env-lab/.env` وعدّل `LOG_LEVEL=DEBUG` ثم افحصه:
   ```bash
   cp examples/sample.env.example /tmp/sdc-env-lab/.env
   python3 examples/check_env.py --env /tmp/sdc-env-lab/.env --example examples/sample.env.example
   ```
2. أنشئ ملفاً معيباً `/tmp/sdc-env-lab/.env.broken` يتضمن سطراً بمسافة غير مقتبسة (`APP_NAME=My AI App`) وقيمة نائبة (`OPENAI_API_KEY=YOUR_API_KEY`) ومفتاحاً وهمياً بصيغة `sk-proj-1234567890abcdefghij123456`، ثم شغّل `check_env.py --env /tmp/sdc-env-lab/.env.broken` وتأكد من خروجه برمز خطأ (`exit 1`) مع سرد كل مشكلة بوضوح.

### المهمة 3 — تشغيل بوابة `pytest` الآلية (5 دقائق)
شغّل حزمة الاختبارات وتأكد من نجاح جميع الحالات الست:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_env_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `02`

- [ ] تشغيل `bash -n examples/setup_project.sh` بنجاح دون أخطاء.
- [ ] التحقق من ظهور `Isolated Env : YES (isolated virtualenv active)` عند تشغيل `check_env.py` ببايثون البيئة المعزولة.
- [ ] التحقق من رصد الأسطر المشوهة والقيم النائبة وصيغ المفاتيح المسربة عبر `validate_env_file()`.
- [ ] اجتياز جميع اختبارات [`tests/test_env_checkpoint.py`](tests/test_env_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
