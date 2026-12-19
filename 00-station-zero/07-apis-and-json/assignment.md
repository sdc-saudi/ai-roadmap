# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | واجهات البرمجة وتنسيق JSON

> **المدة المقترحة:** 20 دقيقة · **المجموعة:** إلزامية لمسارات التطبيق (`Applied Mandatory`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء عميل `httpx` مرن يفشل فوراً عند `401`/`422` ويتعافى تلقائياً من `429` (`Retry-After`) و`500`، والتحقق من عقود JSON العربية بوضع `Pydantic v2` الصارم (`strict=True` و`extra="forbid"`)، واجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_apis_checkpoint.py`](tests/test_apis_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **الفشل الفوري لأخطاء العميل (`401` و`422`)** | `attempts == 1` | عدم إعادة المحاولة إطلاقاً عند خطأ المصادقة أو إدخال فارغ |
| **التعافي من `429` (`Retry-After`) و`500`** | `attempts == 3` + احترام `Retry-After` | التعافي الآلي عبر خادم محلي حقيقي مع تسجيل مدد التأخير الفعلية واستنفاد المحاولات بوضوح |
| **سلامة النص العربي (`UTF-8` Round-Trip)** | `ensure_ascii=False` | وصول النص العربي وتصنيفه وعودته بلا هروب `\u06..` داخل `raw_json` |
| **حماية فخ `bool` كرقم `int`** | رفض `True` و`False` | رفض `True` في كل من `validate_strict_int()` ونموذج `TriageResponse` (`priority` و`char_count` و`input_tokens` و`confidence`) |
| **منع انحراف العقد (`extra="forbid"`)** | `ValidationError` | رفض أي حقل إضافي غير معرف أو تحويل ضمني من `str` إلى `int` |

---

## المهام التطبيقية المطلوبة (20 دقيقة)

### المهمة 1 — مراجعة الخادم المحلي وعميل `httpx` وعقد `Pydantic v2` (6 دقائق)
افحص [`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) وتحقق من:
1. كيف يحتفظ `ResilientMockServer` بعدادات الأعطال داخل كل نسخة خادم بدلاً من متغير عام مشترك قد يفسد عزل الاختبارات.
2. كيف تمنع `FAIL_FAST_STATUS_CODES` إعادة المحاولة عند `401` و`422` بينما تقرأ `parse_retry_after()` ترويسة `Retry-After` عند `429`.
3. كيف يمنع `ConfigDict(strict=True, extra="forbid")` فخ `isinstance(True, int) == True` ويوقف الحقول المجهولة.

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) لعقد استجابة مهيكلة حديثة (8 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 4 (تحدي المتعلّم غير المحلول)** وأكمل دالة `validate_structured_llm_envelope(payload: dict)`:
1. ابنِ نموذج `Pydantic v2` صارماً (`ConfigDict(strict=True, extra="forbid")`) يستبدل بنية `choices[0]` القديمة بعقد حديث يحتوي `response_id` (`StrictStr`)، و`model` (`StrictStr`)، و`status` (`Literal["completed", "incomplete"]`)، و`output_text` (`StrictStr` غير فارغ)، و`usage` (`api_mod.TokenUsage`).
2. تحقق من أن الدالة تقبل استجابة عربية سليمة وتُرجع الكائن المعتمد، وترفض `input_tokens=True` وترفض أي حقل إضافي غير معروف برفع `ValidationError`.
3. تأكد من اختفاء رسالة `[Learner TODO Pending]` واجتياز اختبارات التحقق في الخلية.

### المهمة 3 — تشغيل المختبر المحلي وبوابة `pytest` الآلية (6 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rest_client_and_schema.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_apis_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `08`

- [ ] التحقق من ضبط `timeout` صريح وفصل أخطاء الفشل الفوري (`401`/`422`) عن أخطاء إعادة المحاولة (`429`/`5xx`).
- [ ] التحقق من رفض `bool` كرقم `int` ومنع الحقول الإضافية عبر `Pydantic v2` (`strict=True` و`extra="forbid"`).
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من نجاح العقد الحديث على نصوص عربية.
- [ ] اجتياز جميع اختبارات [`tests/test_apis_checkpoint.py`](tests/test_apis_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
