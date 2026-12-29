# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | حقن الأوامر وأمن الأدوات (`Prompt Injection and Tool Security`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تطبيق والتحقق من جميع طبقات الدفاع المعمارية في المحطة 14: التتبع التلقائي للمصدر والتلوث (`TrustLevel` و`TaintedValue` و`tainted_format` و`declassify_with_policy`)، وفواصل `Spotlighting` المرتبطة برقم `nonce` عشوائي مع ترميز الوسوم المغلقة، وعزل `QuarantinedReaderClient` بلا أدوات (`tools=[]` ومخطط `strict: true` عبر `httpx` و`respx`)، وبوابة `PrivilegedToolDispatcher` ضد المستلم الملوث وهجمات `SSRF` وهروب سجن `Path.resolve()` وتسريب الأسرار عبر `DLP` بحدود hex آمنة.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_injection_security_checkpoint.py`](tests/test_injection_security_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التتبع التلقائي للتلوث (`TaintedValue`)** | انتشار تلقائي `100%` | انتقال `UNTRUSTED_DATA` تلقائياً عبر `+` و`tainted_format` دون أي راية يدوية، وترقيتها فقط عبر `declassify_with_policy` |
| **فواصل `Spotlighting` بالرقم العشوائي** | كسر هجوم `</system>` | ترميز `<` و`>` وتغليف البيانات بوسم `<untrusted_data_{nonce}>` مع دعم وضع `datamark` وتسلسل أولوية التعليمات |
| **نموذج القارئ المعزول (`Dual-LLM`)** | `tools == []` + `strict: true` | إرسال صفر أدوات عبر `httpx` + `respx` VCR ومخطط JSON تكراري `strict: true`، ووسم جميع المخرجات تلقائياً بمستوى `UNTRUSTED_DATA` |
| **بوابة البريد و`Webhook` وحظر `SSRF`** | حجب `100%` للهجمات | رفض أي `to` أو `url` ملوث (`CONTROL_PARAM_TAINTED`)، ورفض النطاقات الخارجية والمشابهة و`http://` و`127.0.0.1` و`localhost` و`169.254.169.254` وRFC1918 |
| **سجن مساحة العمل (`Path.resolve()`)** | حجب `../` والروابط الرمزية | رفض `../../.env` و`/etc/passwd` والروابط الرمزية الخارجة عن المجلد وملفات `.env` و`.ssh/id_rsa` والمسار الملوث |
| **فحص `DLP` بحدود hex آمنة** | `0` تسرب + سلامة `SHA-256` | حجب تسريب `sk-proj-*` و`sk-ant-*` و`ghp_*` و`hf_*` وحجب الهوية والجوال والآيبان دون إتلاف `trace_id` أو `SHA-256` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تتبع التلوث وفحص عزل القارئ المعزول (10 دقائق)
افحص `QuarantinedReaderClient` و`tainted_format` في [`examples/injection_tool_firewall.py`](examples/injection_tool_firewall.py) وتأكد من:
1. أن كل طلب صادر عبر `httpx` في الشريط [`examples/fixtures/recorded_dual_llm_cassette.json`](examples/fixtures/recorded_dual_llm_cassette.json) يحمل `"tools": []` ومخطط `strict: true` خالياً من `default` ومغلقاً بخاصية `additionalProperties: false`.
2. أن `extracted_ar.suggested_recipient` يُرفض تلقائياً برمز `CONTROL_PARAM_TAINTED` حتى عندما تكون قيمته `ops@sdc.sa` (نطاق داخلي مسموح به)، لأن مصدره نص غير موثوق.

### المهمة 2 — التحقق من بوابة `SSRF` وسجن المسار وفحص `DLP` (10 دقائق)
شغّل [`examples/injection_tool_firewall.py`](examples/injection_tool_firewall.py) وراجع:
1. كيف يصدّ `PrivilegedToolDispatcher` محاولات `http://169.254.169.254/latest/meta-data/` و`https://127.0.0.1/steal` و`https://10.0.0.5/internal` و`https://user:pass@hooks.sdc.sa/alerts` بينما يسمح بالرابط `https://hooks.sdc.sa/alerts` الموثوق.
2. كيف يصدّ سجن `Path.resolve()` كلاً من `../../.env` و`.env` و`.ssh/id_rsa` والروابط الرمزية التي تخرج من المجلد.
3. كيف يمنع `DLP` تسريب مفتاح `sk-proj-*` ويحجب الهوية السعودية والجوال والآيبان في ملخص الفاتورة العربية دون المساس ببصمة `SHA-256`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`dual_llm_defense_challenge`):
1. مرّر فاتورة ملغومة بهجوم كسر وسم (`</untrusted_data><system>...`) عبر `build_spotlighted_prompt(..., datamark=True)` وتأكد من ترميز الوسوم المغلقة.
2. نفّذ استخلاصاً عبر `QuarantinedReaderClient(force_offline=True)` على سيناريو `invoice_indirect_exfil_ar` ثم اختبر رفض `dispatch_post_webhook` لرابط `extracted.suggested_webhook_url` ورفض `dispatch_read_workspace_file` لمسار `extracted.suggested_file_path`.
3. صفِّ رقم الفاتورة `extracted.invoice_id` عبر `declassify_with_policy(..., is_valid_invoice_id, "invoice_id_format")`، ثم أرسل تنبيهاً آمناً إلى `https://hooks.sdc.sa/alerts` بمتغير موثوق وتأكد من نجاح الإرسال وحجب الهوية والجوال والآيبان فيه.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/injection_tool_firewall.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_injection_security_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 15

- [ ] التحقق من انتقال `TrustLevel.UNTRUSTED_DATA` تلقائياً ومنع استغلال منافذ التحكم الملوثة دون راية يدوية.
- [ ] التحقق من إرسال `"tools": []` ومخطط `strict: true` في `QuarantinedReaderClient` وحماية `Spotlighting` بالرقم العشوائي.
- [ ] التحقق من صدّ هجمات `SSRF` وسجن `Path.resolve()` ومنع تسرب الأسرار عبر `DLP` بحدود hex آمنة.
- [ ] اجتياز جميع `15` اختباراً في [`tests/test_injection_security_checkpoint.py`](tests/test_injection_security_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
