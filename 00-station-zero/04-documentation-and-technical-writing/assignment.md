# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التوثيق وقابلية إعادة الإنتاج وبطاقة النموذج

> **المدة المقترحة:** 20 دقيقة · **المجموعة:** إلزامية (محطة صفر) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء حزمة توثيق هندسية قابلة لإعادة الإنتاج (`README.md` + `DESIGN_NOTE.md` + `MODEL_CARD.md`) واجتياز فحص `reproducibility_check.py` واختبارات `pytest` آلياً دون ثغرات فحص صوري.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء العتبات التالية آلياً في [`tests/test_docs_checkpoint.py`](tests/test_docs_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **إغلاق ثغرة `glob("*.md")`** | `score == 0` (`passed=False`) | فشل مجلد يحتوي فقط على ملف `notes.md` فارغ بدلاً من منحه نقاطاً وهمية |
| **اكتمال ركائز `README.md` الأربع** | `4 / 4 sections` | التحقق من وجود الإعداد (`Setup`)، وقفل الاعتماديات (`Pinning`)، وأمر إعادة التشغيل (`Reproduction Command`)، والمخرجات المتوقعة مع `seed` |
| **التحقق الهيكلي من `ADR / Design Note`** | `ok == True` | قبول [`examples/sample_design_note.md`](examples/sample_design_note.md) ورفض مذكرة تفتقر للتاريخ أو لبديلين للمقارنة أو للقرار |
| **التحقق الهيكلي من `AI Model Card`** | `6 / 6 pillars` | قبول [`examples/sample_model_card.md`](examples/sample_model_card.md) ورفض بطاقة تفتقر للأرقام الكمية أو حدود الاستخدام أو مخاطر `PDPL`/التحيز |
| **درجة مشروع متكامل** | `100 / 100` (`passed=True`) | اجتياز مشروع مؤقت مكتمل (`README.md` + `pyproject.toml` + `.gitignore` + `DESIGN_NOTE.md` + `MODEL_CARD.md`) بالكامل |

---

## المهام التطبيقية المطلوبة (20 دقيقة)

### المهمة 1 — إثبات فشل الفحص على مجلد صوري (5 دقائق)
أنشئ مجلداً تجريبياً في `/tmp/sdc-docs-empty` وضع فيه ملف `notes.md` فارغاً فقط، ثم شغّل المدقق وتأكد من فشله بدرجة `0/100`:

```bash
mkdir -p /tmp/sdc-docs-empty && : > /tmp/sdc-docs-empty/notes.md
PYTHONDONTWRITEBYTECODE=1 python3 examples/reproducibility_check.py /tmp/sdc-docs-empty
```

### المهمة 2 — بناء حزمة توثيق كاملة قابلة لإعادة الإنتاج (10 دقائق)
أنشئ مجلداً تجريبياً `/tmp/sdc-docs-lab` وأضف إليه الملفات الخمسة الصريحة:
1. ملف `README.md` يضم الأقسام الأربعة الإلزامية: الإعداد (`Setup`)، وتثبيت الإصدارات (`pyproject.toml`/`uv.lock`)، وأمر إعادة التشغيل داخل كتلة كود، والمخرجات المتوقعة مع ثابت التهيئة العشوائية (`random_state=42`).
2. ملف `pyproject.toml` (أو `requirements.txt`) غير فارغ، وملف `.gitignore` غير فارغ.
3. مذكرة قرار معماري `DESIGN_NOTE.md` مسترشدة بنموذج [`examples/sample_design_note.md`](examples/sample_design_note.md).
4. بطاقة نموذج `MODEL_CARD.md` مسترشدة بنموذج [`examples/sample_model_card.md`](examples/sample_model_card.md) تتضمن أرقام تقييم حقيقية وقيود `PDPL` والتحيز.

افحص مجلدك وتأكد من تحقيق `100/100` وحالة `PASS`:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/reproducibility_check.py /tmp/sdc-docs-lab
```

### المهمة 3 — تشغيل التحقق الذاتي وبوابة `pytest` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/reproducibility_check.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_docs_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `05`

- [ ] التحقق من فشل مجلد `notes.md` الفارغ بدرجة `0/100` في `reproducibility_check.py`.
- [ ] تحقيق `100/100` لمجلد `/tmp/sdc-docs-lab` مع ملفات `README.md` و`DESIGN_NOTE.md` و`MODEL_CARD.md`.
- [ ] مراجعة التغطية الكاملة لعناصر `Model Card` الستة (بما فيها خارج النطاق ومقاييس الأداء حسب اللغة و`PDPL`).
- [ ] اجتياز جميع اختبارات [`tests/test_docs_checkpoint.py`](tests/test_docs_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
