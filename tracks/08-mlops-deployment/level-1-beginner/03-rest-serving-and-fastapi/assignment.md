# الواجب الخفيف — `REST serving and FastAPI` | تقديم النماذج عبر REST و FastAPI

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** إضافة مسار التنبؤ الدفعي `/predict/batch` مع تمرير ترويسة التتبع `X-Request-ID`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/rest_serving_sim.py`](examples/rest_serving_sim.py) وراجع سلوك `/health` و`/ready` و`/predict` قبل تحميل النموذج وبعده.
2. **الخطوة 2:** أضف مسار `POST /predict/batch` داخل `ModelServiceRouter.handle()` يستقبل قائمة `items` (بحد أقصى `16` عنصراً) ويتحقق من كل عنصر باستخدام `PredictRequest.model_validate()`.
3. **الخطوة 3:** ارفض أي طلب دفعي فارغ أو يتجاوز `16` عنصراً برمز حالة `422`.
4. **الخطوة 4:** أضف ترويسة `x-request-id` إلى `HTTPResponse.headers` في طلبات `/predict` و`/predict/batch` ثم اختبر المسار الجديد باستخدام `assert`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إرجاع `503` على `/predict/batch` قبل تحميل النموذج، و`422` عند إرسال `0` أو `17` عنصراً.
- [ ] إرجاع قائمة نتائج مرتبة بنفس ترتيب المدخلات برمز `200` للدفعة الصالحة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/rest_serving_sim.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من حجم الدفعة أولاً:
   ```python
   items = (body or {}).get("items")
   if not isinstance(items, list) or not (1 <= len(items) <= 16):
       return HTTPResponse(422, headers, {"detail": "items must contain 1..16 predictions"})
   ```
2. مرّر `headers["x-request-id"] = str((body or {}).get("batch_id", "batch-unknown"))`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
