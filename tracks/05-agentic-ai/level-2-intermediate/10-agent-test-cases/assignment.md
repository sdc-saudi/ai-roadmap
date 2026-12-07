# الواجب الخفيف — `Agent test cases` | حالات اختبار الوكلاء

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** إضافة تحقق ترتيب جزئي (Subset Ordered) وسيناريو حد الخطوات

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/agent_test_suite.py`](examples/agent_test_suite.py) ولاحظ نجاح الحالات الثلاث وفشل الحالة السلبية `SCN-NEG` عمداً.
2. **الخطوة 2:** أضف سيناريو `SCN-04` يختبر فشل `max_steps` عندما يرجع الوكيل `steps=5` لسيناريو حده `max_steps=3`.
3. **الخطوة 3:** أضف تحققاً في `evaluate_scenario` يرفض أي `ToolInvocation` لأداة `get_order` إذا كانت قيمة `order_id` فارغة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اجتياز `SCN-01`..`SCN-03` وفشل `SCN-04` برسالة `Step budget exceeded`.
- [ ] اكتشاف `order_id` الفارغ تلقائياً في تقرير أخطاء السيناريو.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/agent_test_suite.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من `if call.name == "get_order" and not str(call.args.get("order_id", "")).strip():`.
2. مرّر دالة `lambda` ترجع `steps=5` لاختبار `SCN-04`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
