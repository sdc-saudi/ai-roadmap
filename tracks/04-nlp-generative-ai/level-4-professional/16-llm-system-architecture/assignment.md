# الواجب الخفيف — `LLM system architecture` | معمارية أنظمة النماذج اللغوية الكبيرة

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** عزل الكاش الدلالي حسب دور المستخدم (`role-scoped cache`) ومنع تسرّب إجابات `admin` إلى `guest`، مع حساب نسبة التوفير المالي.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/llm_gateway_architecture.py`](examples/llm_gateway_architecture.py) وراجع مسارات `telemetry` الخمسة.
2. **الخطوة 2:** حدّث `SemanticCache` و`LLMGateway.handle(prompt, role='member')` بحيث لا تتطابق مدخلات الكاش إلا ضمن الدور (`role`) نفسه.
3. **الخطوة 3:** أضف دالة `gateway_savings_report(telemetry, baseline_pro_cost=0.012)` تحسب التكلفة الفعلية مقابل تكلفة إرسال جميع الطلبات الآمنة إلى مستوى `Pro`.
4. **الخطوة 4:** اختبر إرسال نفس السؤال أولاً بصلاحية `'admin'` ثم بصلاحية `'guest'` وتأكد من عدم حدوث `cache hit` مشترك بين الدورين.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] عدم إرجاع إجابة مخزنة لدور `'admin'` عند طلبها بدور `'guest'`.
- [ ] حصول `'guest'` على `cache hit` فقط عند تكرار نفس السؤال ضمن دوره `'guest'`.
- [ ] طباعة تقرير التوفير بنسبة موجبة واضحة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/llm_gateway_architecture.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف حد ميزانية يومي `daily_budget_usd` داخل `LLMGateway` يوجّه كل الطلبات إلى `mini` تلقائياً عند بلوغ `80%` من السقف.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. خزّن `(role, char_vec(query), answer)` داخل `SemanticCache.entries` وافحص `entry_role == role` داخل `lookup`.
2. لحساب خط الأساس في `gateway_savings_report`: اضرب عدد الطلبات غير المحظورة (`status == 'ok'`) في `0.012`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
