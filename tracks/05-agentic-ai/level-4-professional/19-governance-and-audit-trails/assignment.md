# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الحوكمة وسجلات التدقيق (`Governance and Audit Trails`)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`) · **الصيغة:** دراسة حالة وورقة عمل (`case_study_worksheet`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من سجل تدقيق إلحاقي دائم بصيغة `.jsonl` محمي بترابط `SHA-256` وتوقيع `HMAC-SHA256` عبر `hmac.compare_digest` وتدوير `key_id`، مع فرض ثلاثية المساءلة (`acting_human_id -> delegating_agent_id -> tool_name`) والتنقيح المسبق الآمن للست عشري وفق `SDAIA / PDPL`، واستكمال دراسة الحالة المفتوحة في [`worksheet.md`](worksheet.md).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_audit_ledger_checkpoint.py`](tests/test_audit_ledger_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **سجل `.jsonl` الدائم وإعادة التحميل** | إلحاق وإعادة تحميل حتمي من القرص | صمود السجل عبر نسخ جديدة من `SignedAuditLedger` وربط `GENESIS_HASH -> prev_hash -> entry_hash` |
| **توقيع `HMAC-SHA256` ومقاومة التزوير** | رفض إعادة حساب `SHA-256` دون المفتاح | فشل `verify_ledger()` برمز `HMAC_MISMATCH` عند تعديل قيد وإعادة حساب `entry_hash` دون مفتاح `HMAC` |
| **تدوير `key_id` في منتصف السجل** | تحقق تاريخي + رفض المفتاح المجهول | اجتياز التحقق لقيود `k-2026-q1` و`k-2026-q2` معاً ورفض `UNKNOWN_KEY_ID` عند غياب المفتاح |
| **كشف التعديل والحذف واقتطاع الذيل** | `HASH_MISMATCH` و`SEQUENCE_GAP` و`TAIL_TRUNCATION_DETECTED` | رصد تعديل المنتصف وحذف السطر واقتطاع آخر القيود عبر `LedgerCheckpoint` و`checkpoint_head_hash` |
| **سلسلة المساءلة وتنقيح `SDAIA / PDPL`** | `0` بيانات شخصية مكشوفة + سلامة `32/64-hex` | فرض `acting_human_id`/`delegating_agent_id`/`tool_name` وحجب الهوية والجوال والآيبان والبريد و`sk-proj-`/`sk-ant-`/`ghp_`/`hf_` |
| **تغطية الأطر الثلاثة ونظافة ورقة العمل** | `SDAIA_PDPL` + `EU_AI_ACT` + `NIST_AI_RMF` | التحقق من `ComplianceControlMapping` ومن أن [`worksheet.md`](worksheet.md) غير مملوء مسبقاً وعدم وجود `notebook.ipynb` |

---

## المهام التطبيقية المطلوبة (20 دقيقة)

### المهمة 1 — تشغيل وتحليل سجل التدقيق الموقّع (7 دقائق)
شغّل [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) وافحص مخرجاته للتأكد من:
1. تنقيح البريد الإلكتروني والجوال السعودي والهوية الوطنية والآيبان ومفاتيح `sk-proj-` و`ghp_` قبل حساب `entry_hash` أو الكتابة إلى ملف `.jsonl` مع بقاء معرّف `trace_id` الست عشري سليماً.
2. كشف ثلاثة أنماط تلاعب منفصلة: التعديل في منتصف السلسلة (`HASH_MISMATCH`)، حذف سطر (`SEQUENCE_GAP`)، واقتطاع الذيل (`TAIL_TRUNCATION_DETECTED`).

### المهمة 2 — تدقيق تدوير المفاتيح ونقاط الفحص الموقّعة (6 دقائق)
افحص `rotate_key()` و`create_checkpoint()` و`verify_ledger()` في [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) وفسّر:
1. لماذا لا يؤدي تدوير المفتاح النشط من `k-2026-q1` إلى `k-2026-q2` إلى إبطال السجلات التاريخية الموقّعة بالمفتاح الأول؟
2. كيف يمنع تخزين `LedgerCheckpoint` في مخزن معزول (`WORM`) مهاجماً من حذف آخر قيود اليوم دون أثر؟

### المهمة 3 — استكمال ورقة عمل دراسة الحالة المفتوحة (7 دقائق)
افتح [`worksheet.md`](worksheet.md) واملأ جميع الأقسام العملية:
1. دوّن وسوم التنقيح ورموز فشل التحقق الفعلية في القسم 2.
2. استكمل مصفوفة الحوكمة متعددة الأطر (`SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`) في القسم 3 بتحديد الضوابط ومعايير القبول والمالكين وقرارات الاعتماد.
3. اكتب سياسة تدوير المفاتيح والاحتفاظ في القسم 4 وقرار الإطلاق النهائي (`Go / No-Go`) في القسم 5.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/audit_trail_governor.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_audit_ledger_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 20

- [ ] استيعاب الفرق الأمني بين سلسلة `SHA-256` وحدها وبين توقيع `HMAC-SHA256` وتدوير `key_id`.
- [ ] التحقق من كشف التعديل والحذف واقتطاع الذيل عبر `LedgerCheckpoint` و`checkpoint_head_hash`.
- [ ] استكمال جميع حقول [`worksheet.md`](worksheet.md) بوضوح وربطها بأطر `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`.
- [ ] اجتياز جميع `13` اختباراً في [`tests/test_audit_ledger_checkpoint.py`](tests/test_audit_ledger_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
