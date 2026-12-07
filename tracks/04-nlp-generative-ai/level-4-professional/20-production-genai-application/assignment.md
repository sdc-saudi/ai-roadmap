# الواجب الخفيف — `Production GenAI application` | تطبيق ذكاء توليدي في بيئة الإنتاج

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** توسيع `slo_summary()` بحساب `cache_hit_rate` و`block_rate` وإضافة بوابة فحص مخرجات (`validate_slo_gate`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/production_genai_app.py`](examples/production_genai_app.py) وراجع مخرجات الطلبات الأربعة وملخص `slo_summary`.
2. **الخطوة 2:** حدّث `slo_summary()` ليحسب `cache_hit_rate` (نسبة الطلبات ذات `status == 'cache_hit'`) و`block_rate` (نسبة الطلبات المحجوبة).
3. **الخطوة 3:** أضف دالة `validate_slo_gate(slo, max_p95_ms=50.0)` تعيد `True` فقط إذا لم يتسرب أي PII وكان `p95_ms <= max_p95_ms`.
4. **الخطوة 4:** أضف طلباً خامساً `R5` باللغة الإنجليزية يختبر استرجاع `'ENG-02'` حول `INT4 quantization` وتأكد من نجاحه.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] حساب `cache_hit_rate` و`block_rate` بدقة ضمن `slo_summary()`.
- [ ] رجوع `True` من `validate_slo_gate` عند التزام الخدمة بالحدود.
- [ ] استرجاع `'ENG-02'` للسؤال الإنجليزي المضاف.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/production_genai_app.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف تصدير السجلات التشغيلية (`telemetry`) إلى ملف `JSONL` مؤقت مع التأكد من عدم وجود أي بريد أو مفتاح سري في الأسطر المكتوبة.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `sum(1 for e in self.telemetry if e['status'] == 'cache_hit') / max(len(self.telemetry), 1)` لحساب معدل إصابة الكاش.
2. لربط السؤال الإنجليزي بالوثيقة `ENG-02`، تأكد من احتواء السؤال على كلمات مثل `quantization INT4`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
