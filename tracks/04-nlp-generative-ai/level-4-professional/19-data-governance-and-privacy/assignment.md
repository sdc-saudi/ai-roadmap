# واجب إثبات البناء — `Data Governance & Privacy` | حوكمة البيانات والخصوصية

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Level 4: Professional`)
> **الهدف:** إكمال ورقة العمل [`worksheet.md`](worksheet.md) بأرقام قياس حقيقية من `Qwen2ForCausalLM` واختبار بوابة الامتثال `SDAIA/PDPL + EU AI Act` عبر `pytest`.

---

## المطلوب تنفيذه (`Proof-of-Build Tasks`)

1. **تشغيل المدقق واستخراج التقرير:** نفّذ [`examples/privacy_governance_auditor.py`](examples/privacy_governance_auditor.py) مع خيار `--out-json /tmp/s19_audit.json` واملأ جميع الجداول الفارغة والأسئلة التحليلية في [`worksheet.md`](worksheet.md) استناداً إلى القيم الفعلية في التقرير.
2. **التحقق من تدوير مفاتيح `HMAC-SHA256`:** أضف إصدار مفتاح ثالث (`k2027-q1`) إلى `KeyRing` وتحقق من أن المعرّف نفسه (`EMP-402`) يعطي بصمة ثابتة داخل `k2027-q1` وبصمة غير قابلة للربط مقارنة بالإصدار `k2026-q4`.
3. **اختبار عزل البيانات المصنّفة `restricted`:** شغّل المدقق على إعداد يضبط `data_classification="restricted"` مع `uses_external_api=True` وتأكد من عودة حالة `BLOCKED` ورمز الخروج `1` بسبب الضابط `PDPL-05`.
4. **اجتياز بوابة `pytest` بالكامل:** نفّذ حزمة الاختبارات وتأكد من نجاح جميع الحالات الست دون أي تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_governance_checkpoint.py
```

---

## معايير القبول والتحقق الذاتي (`Acceptance Criteria`)

- [ ] تعبئة جميع الحقول الفارغة في [`worksheet.md`](worksheet.md) بأرقام حقيقية مطابقة لملف `/tmp/s19_audit.json`.
- [ ] التحقق من تنقيح جميع فئات البيانات الشخصية السعودية الخمس (بما فيها الأرقام العربية المشرقية `١٠٩٨٧٦٥٤٣٢`) مع `zero_raw_pii_remaining == True`.
- [ ] إثبات قفزة تعرّض الكناري (`exposure_bits = 6.0` و`canary_rank = 1`) عند التدريب الخام مقارنة بالتدريب المنقّح (`gate_passed == True`).
- [ ] نجاح تشغيل المدقق الطرفي (`exit 0` لملف `approved` و`exit 1` لملف `blocked`) واجتياز جميع اختبارات [`tests/test_governance_checkpoint.py`](tests/test_governance_checkpoint.py).

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- أضف قاعدة كشف بطاقات الدفع (`16` رقماً) مدعومة بتحقق خوارزمية **Luhn** في `PII_RULES` حتى لا تلتقط أرقام الفواتير العادية كأخطاء إيجابية كاذبة، ثم أضف دالة `prune_expired_logs(records, max_age_days=30)` لحذف السجلات المنتهية تلقائياً.

---

[العودة إلى صفحة المحطة 19](README.md)
