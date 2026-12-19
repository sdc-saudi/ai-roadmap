# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | بايثون الهندسية وهيكلة الحزم

> **المدة المقترحة:** 35 دقيقة · **المجموعة:** إلزامية (محطة صفر) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء دوال بايثون نقية مكتوبة الأنواع، وعزل السجلات المعيبة صراحةً دون ابتلاع الأخطاء، والتحقق من ملف `pyproject.toml` مع اجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_python_checkpoint.py`](tests/test_python_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **أمان المعاملات الافتراضية وعدم الطفرة** | `100% isolated` | استدعاء `append_audit_tag()` مرتين يعيد قائمتين مستقلتين ولا يعدّل قائمة المستدعي الأصلية |
| **ثبات السجل وحماية فخ `bool`** | `FrozenInstanceError` + `ValueError` | منع تعديل `TicketRecord` بعد الإنشاء ورفض `priority=True` أو خارج `1..5` |
| **التدفق الكسول والوضع الصارم** | `isinstance(..., Iterator)` | التحقق من أن `parse_raw_records()` مولد فعلي وأن `strict=True` يرفع `PipelineValidationError` بالسطر والحقل |
| **عزل الصفوف المعيبة (`Quarantine`)** | `acceptance_rate == 0.5` | فصل الصفوف الصالحة عن الصفوف المرفوضة (`category` و`tags`) مع تصفية `filter_records_by_min_words()` |
| **التحقق من `pyproject.toml`** | `100% validated` | قبول [`examples/sample_pyproject.toml`](examples/sample_pyproject.toml) ورفض الملف الناقص أو ذي الصياغة المكسورة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة النماذج المهيكلة وعزل الأخطاء (10 دقائق)
افحص [`examples/typed_pipeline.py`](examples/typed_pipeline.py) و[`examples/sample_pyproject.toml`](examples/sample_pyproject.toml)، وتحقق من:
1. كيف يمنع `@dataclass(frozen=True, slots=True)` التعديل العشوائي ويقلل استهلاك الذاكرة.
2. كيف يلتقط `ingest_records_with_quarantine()` أخطاء النطاق (`PipelineValidationError`) في قائمة `rejected` بدلاً من تجاهلها صمتاً.
3. كيف يتحقق `validate_pyproject_manifest()` من حقول PEP 621 الإلزامية باستخدام `tomllib`.

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 4 (تحدي المتعلّم غير المحلول)** وأكمل الدالة `filter_and_tag_urgent_tickets()`:
1. تصفية السجلات التي يحقق فيها السجل شرط `rec.word_count >= min_words` و`rec.priority <= max_priority`.
2. إنشاء نسخة محدثة من الوسوم عبر `append_audit_tag(rec.tags, audit_tag)` دون تعديل أي بنية أصلية.
3. إرجاع قاموس يجمع معرفات التذاكر المقبولة حسب الفئة (`dict[str, list[str]]`) والتحقق منه على بيانات عربية وإنجليزية مختلطة.

### المهمة 3 — تشغيل خط المعالجة وبوابة `pytest` الآلية (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل دون أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/typed_pipeline.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_python_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `03`

- [ ] تشغيل [`examples/typed_pipeline.py`](examples/typed_pipeline.py) بنجاح ومراجعة تقرير السجلات الصالحة والمعزولة.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من اختفاء رسالة `[Learner TODO Pending]`.
- [ ] التحقق من أن `append_audit_tag()` لا يُسرب عناصر بين الاستدعاءات ولا يعدّل قائمة المستدعي.
- [ ] اجتياز جميع اختبارات [`tests/test_python_checkpoint.py`](tests/test_python_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
