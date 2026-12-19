# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | هندسة الأوامر والمخرجات المهيكلة

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من خط استخراج مهيكل صارم عبر `Pydantic v2` و`httpx` و`respx` يعزل مدخلات المستخدم ويعالج نتائج الإنتاج الأربعة آلياً دون أي خدع تعبيرات نمطية.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء المعايير التالية آلياً في [`tests/test_structured_output_checkpoint.py`](tests/test_structured_output_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صرامة عقد `Pydantic v2`** | `100% strict` | رفض الحقول الإضافية (`extra="forbid"`)، ورفض النصوص بدلاً من القيم المنطقية (`"true"`)، ورفض تغليف Markdown الثلاثي (`json fence`) دون أي ترقيع نمطي |
| **القواعد العابرة للحقول** | `100% enforced` | فرض `needs_human=True` و`escalation_reason` غير فارغ و`target_sla_hours <= 4` لكل تذكرة `urgent`، ومنع `security + low` |
| **تصدير المخطط التكراري** | `strict: true` | احتواء الجذر وجميع تعريفات `$defs` المتداخلة على `additionalProperties: false` وقائمة `required` الكاملة |
| **نتائج الإنتاج الأربعة** | `4 / 4 verified` | التحقق من النجاح المباشر، والإصلاح في محاولة ثانية برسالة `ValidationError`، و`RefusalResult` بلا إعادة، و`IncompleteOutputError` بلا إعادة |
| **عزل وسوم الإدخال** | `0 breakout` | تهريب أي وسم `</ticket_input>` داخل نص التذكرة قبل إدراجه في الموجه |
| **زمن التشغيل دون اتصال** | `< 3s` | اجتياز جميع اختبارات `pytest` حتمياً عبر شريط `respx` VCR دون اتصال شبكي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة العقد الصارم وتصدير JSON Schema التكراري (10 دقائق)
افحص [`examples/structured_extractor.py`](examples/structured_extractor.py) وتأكد من فهمك الدقيق للنقاط التالية:
1. كيف يمنع `ConfigDict(extra="forbid", strict=True)` تسرب المفاتيح الزائدة وتحويل النصوص الضمني؟
2. لماذا تحذف دالة `export_openai_strict_schema()` المفاتيح المرافقة لعقدة `$ref` وتضيف `additionalProperties: false` داخل `$defs.RoutingDecision`؟
3. كيف تمنع دالة `sanitize_ticket_for_delimiter()` كسر الوسم `<ticket_input>` عند حقن أوامر خبيثة؟

### المهمة 2 — التحقق من مصفوفة نتائج الإنتاج الأربعة عبر شريط VCR (15 دقيقة)
راجع الحالات المسجلة في [`examples/fixtures/recorded_extraction_cassette.json`](examples/fixtures/recorded_extraction_cassette.json) وشغّل الاختبارات للتحقق من كل مسار:

| السيناريو | المعرف في الشريط | السلوك المطلوب |
| :--- | :--- | :--- |
| **1. نجاح مباشر عربي وإنجليزي** | `INV-2026-441` و`ERR_504` و`SEC-901` | عودة `ExtractionSuccess` في `attempts == 1` و`repaired == False` مع تجاهل محاولة الحقن في `SEC-901` |
| **2. إصلاح خرق قواعد العمل** | `PAY-OUTAGE-77` و`SUB-310` | فشل المحاولة الأولى ثم تمرير نص `ValidationError` الدقيق للمحاولة الثانية ونجاحها في `attempts == 2` |
| **3. رفض صريح من النموذج** | `HARVEST-CREDS-00` | عودة `RefusalResult` بعد طلب HTTP واحد فقط (`attempts == 1`) دون أي إعادة محاولة |
| **4. مخرج مبتور بسبب الرموز** | `LONG-LOG-DUMP-88` | رفع `IncompleteOutputError(reason="max_output_tokens")` فوراً بعد طلب واحد (`attempts == 1`) |
| **5. استنفاد محاولات الإصلاح** | `BROKEN-SCHEMA-99` | التوقف المحدود ورفع `ExtractionValidationExhaustedError` بعد `max_repairs + 1` محاولات فقط |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أنشئ نموذج `Pydantic v2` فرعياً صارماً `AuditEnrichedTicket` يوسّع `TicketExtraction` بإضافة حقل `confidence_band: Literal["low", "medium", "high"]` وحقل `requires_compliance_log: bool`.
2. أضف `@model_validator(mode="after")` يفرض `requires_compliance_log == True` لكل تذكرة من فئة `security` أو `billing` بأولوية `urgent`.
3. صدّر مخططه عبر `export_openai_strict_schema()` وتأكد من وجود `additionalProperties: false` وقبول الحالة السليمة ورفض الحالة المخالفة.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتيازها بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/structured_extractor.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_structured_output_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `03b`

- [ ] تشغيل [`examples/structured_extractor.py`](examples/structured_extractor.py) والتحقق من ظهور شعار `MODE=OFFLINE_VCR_CASSETTE` (أو `MODE=LIVE_API` عند ضبط المفتاح).
- [ ] اجتياز جميع اختبارات [`tests/test_structured_output_checkpoint.py`](tests/test_structured_output_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من التصدير التكراري لمخطط `JSON Schema`.
- [ ] التأكد من عدم إعادة محاولة حالات `refusal` أو `incomplete` وعدم الاعتماد على أي تعبيرات نمطية لتنظيف `JSON`.

[العودة إلى صفحة المحطة](README.md)
