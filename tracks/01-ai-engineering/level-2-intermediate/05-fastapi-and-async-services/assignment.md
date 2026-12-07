# الواجب الخفيف — `FastAPI & async services` | خدمات FastAPI والبرمجة غير المتزامنة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** مقارنة سرعة التنفيذ المتزامن مع حد `Semaphore` مختلف والتأكد من عزل الإخفاقات عبر `return_exceptions=True`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/async_ai_service.py`](examples/async_ai_service.py) ولاحظ تسارع المعالجة عند `max_concurrency=3`.
2. **الخطوة 2:** جرّب تغيير `max_concurrency` إلى `6` ثم إلى `2` وقس أثر ذلك على الزمن الإجمالي للدفعة.
3. **الخطوة 3:** أضف دالة محاكاة لطلب يفشل باستثناء غير متوقع (`RuntimeError`) مع آخر سليم، واستخدم `asyncio.gather(..., return_exceptions=True)` بحيث لا يُلغى باقي الطلبات في الدفعة عند فشل طلب واحد.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] فهم أن `Semaphore` يوازن بين السرعة وحماية المزوّد من `429 Rate Limit`.
- [ ] معالجة فشل طلب واحد داخل الدفعة لا توقف تنفيذ الطلبات الأخرى.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/async_ai_service.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. عند استخدام `return_exceptions=True`:
   ```python
   raw_results = await asyncio.gather(*tasks, return_exceptions=True)
   for item in raw_results:
       if isinstance(item, Exception):
           # log safe error response instead of crashing the batch
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
