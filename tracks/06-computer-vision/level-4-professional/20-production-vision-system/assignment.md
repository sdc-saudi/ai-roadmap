# الواجب الخفيف — `Production vision system` | نظام رؤية حاسوبية جاهز للإنتاج

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة تسجيل قياسات الإطارات بصيغة `JSONL` والتحقق من رفض بوابة الإطلاق عند تجاوز ميزانية الزمن `SLO`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/production_vision_system.py`](examples/production_vision_system.py) وافحص تقرير `release_summary`.
2. **الخطوة 2:** أضف دالة `export_telemetry_jsonl(records)` التي تحوّل مخرجات الإطارات إلى نصوص `JSON` سطرية جاهزة للمراقبة دون حفظ أي بكسلات خام.
3. **الخطوة 3:** أنشئ مثيلاً ثانياً من `ProductionVisionSystem(slo_budget_ms=0.05)` (ميزانية مستحيلة التحقيق) ومرّر الإطارات الستة عليه.
4. **الخطوة 4:** تأكد أن المثيل الثاني يعيد `release_status == "BLOCKED"` مع احتفاظ المثيل القياسي بحالة `"APPROVED"`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] خلو سجلات `JSONL` تماماً من مصفوفات البكسلات الخام (`Zero Raw PII in Logs`).
- [ ] عمل بوابة `release_summary` بصرامة وإرجاع `"BLOCKED"` عند خرق ميزانية `p95`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/production_vision_system.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لتوليد نص `JSONL`:
   ```python
   jsonl_text = "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)
   ```
2. راقب أن `release_summary` يتحقق من كلا الشرطين معاً: `privacy_ok and slo_ok`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
