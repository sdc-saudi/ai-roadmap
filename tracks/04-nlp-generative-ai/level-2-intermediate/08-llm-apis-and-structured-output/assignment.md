# الواجب الخفيف — `LLM APIs and structured output` | واجهات النماذج اللغوية والمخرجات المهيكلة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة قيد طول لقائمة `entities` (من `1` إلى `5` عناصر) واختبار محوّل يفشل دائماً للتحقق من سقف `max_retries`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/structured_llm_adapter.py`](examples/structured_llm_adapter.py) وتابع حقل `repaired` في سجل التنفيذ.
2. **الخطوة 2:** حدّث `validate_nlp_schema` بحيث ترفض أي قائمة `entities` فارغة أو تحوي أكثر من `5` عناصر برسالة `ValueError` واضحة.
3. **الخطوة 3:** أنشئ صف محاكاة `AlwaysBrokenAdapter` يعيد نصاً غير صالح (`'not json'`) في كل محاولة.
4. **الخطوة 4:** تحقق من أن `StructuredOutputClient(AlwaysBrokenAdapter(), max_retries=2)` يرفع `RuntimeError` بعد `3` محاولات بالضبط.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض قائمة `entities = []` أو قائمة من `6` عناصر.
- [ ] إيقاف حلقة إعادة المحاولة عند استنفاد `max_retries` ورفع `RuntimeError`.
- [ ] بقاء الاختبارات الأصلية ناجحة تماماً.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/structured_llm_adapter.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف قياس عدد الرموز التقديري (`input_tokens`، `output_tokens`) وتكلفتها لكل محاولة داخل `self.history`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق داخل `validate_nlp_schema`: `if not (1 <= len(data['entities']) <= 5): raise ValueError(...)`.
2. عدد المحاولات الإجمالي يساوي `1 + max_retries` لأن الحلقة تبدأ بالمحاولة الأولى `1`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
