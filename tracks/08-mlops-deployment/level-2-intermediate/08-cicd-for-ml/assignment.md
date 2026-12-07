# الواجب الخفيف — `CI/CD for ML` | التكامل والتسليم المستمر لتعلّم الآلة

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة بوابة منع تسرب البيانات (`Data Leakage Gate`) بين مجموعتي التدريب والتقييم داخل خط التكامل المستمر (`CI`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** راجع [`examples/ml_ci_workflow.reference.yml`](examples/ml_ci_workflow.reference.yml) وشغّل [`examples/ml_ci_runner.py`](examples/ml_ci_runner.py).
2. **الخطوة 2:** أنشئ دالة `gate_data_leakage(train_ids: set[str], eval_ids: set[str]) -> GateResult` تفحص التقاطع بين معرّفات التدريب والتقييم وترفض التنفيذ إذا وُجد أي تداخل.
3. **الخطوة 3:** أدرج `gate_data_leakage` قبل بوابة مقارنة المقاييس داخل `run_ci_pipeline()`.
4. **الخطوة 4:** أضف اختبار `assert` يمرر عينة متداخلة (`{"id-1", "id-2"}` مع `{"id-2", "id-3"}`) ويتحقق من إيقاف خط التكامل المستمر (`CI`) فوراً.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] منع الترقية فوراً عند وجود أي معرف مشترك بين التدريب والتقييم.
- [ ] استمرار نجاح المرشح النظيف عبر جميع البوابات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ml_ci_runner.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من التقاطع عبر المجموعات:
   ```python
   overlap = sorted(train_ids & eval_ids)
   if overlap:
       return GateResult("2b_leakage_gate", False, f"Train/eval ID leakage detected: {overlap[:3]}")
   return GateResult("2b_leakage_gate", True, "Zero train/eval overlap")
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
