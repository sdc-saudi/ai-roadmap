# الواجب الخفيف — `Losses and optimizers` | دوال الخسارة والمحسّنات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** إضافة دالة خسارة الانتروبيا المتقاطعة الثنائية المستقرة (`Binary Cross-Entropy with Logits`) واختبار أثر تغيير عامل الزخم.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/losses_and_optimizers.py`](examples/losses_and_optimizers.py) وسجّل الخسارة النهائية لكل محسّن.
2. **الخطوة 2:** اكتب دالة `bce_with_logits(logit, target)` باستخدام الصيغة المستقرة عددياً: `max(logit, 0) - logit * target + math.log1p(math.exp(-abs(logit)))`.
3. **الخطوة 3:** اختبر الدالة على قيم متطرفة مثل `logit = 500.0, target = 1.0` و`logit = -500.0, target = 0.0` وتأكد من عدم حدوث `OverflowError`.
4. **الخطوة 4:** قارن تقارب `Momentum` عند `momentum=0.5` مقابل `momentum=0.9` على دالة `rosenbrock`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تعيد `bce_with_logits(500.0, 1.0)` قيمة قريبة جداً من `0.0` دون أخطاء عددية.
- [ ] ينخفض `final_loss` لدى `AdamW` مقارنة بمحسّن `SGD` البسيط بنفس عدد الخطوات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/losses_and_optimizers.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف دعم `Nesterov Momentum` إلى `OptimizerRunner` وقارن سرعة التقارب.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تضمن الدالة `math.log1p(x)` دقة عالية عندما تكون `math.exp(-abs(logit))` صغيرة جداً.
2. تحقق من أن `target` ينحصر في `{0.0, 1.0}` عند الحساب.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
