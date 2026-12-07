# الواجب الخفيف — `Experiment tracking` | تتبع التجارب البرمجية

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** توسيع `ExperimentTracker` لترشيح التجارب ضمن سقف زمن الاستجابة ومقارنة أي تشغيلين مباشرة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/experiment_tracker.py`](examples/experiment_tracker.py) وراجع جدول مقارنة التشغيلات الأربعة.
2. **الخطوة 2:** أضف دالة `filter_runs(exp_name, min_f1, max_p95_ms)` داخل `ExperimentTracker` تُعيد التشغيلات التي تحقق معاً `f1_score >= min_f1` و`p95_latency_ms <= max_p95_ms`.
3. **الخطوة 3:** أضف دالة `compare_runs(run_a_id, run_b_id)` تطبع الفروقات في `params` والفارق الرقمي في `f1_score` و`p95_latency_ms`.
4. **الخطوة 4:** اختبر عبر `assert` أن `filter_runs("fraud-risk-v2", min_f1=0.85, max_p95_ms=20.0)` تستبعد `run-04` البطيء (`48.0 ms`) وتُبقي `run-02` و`run-03`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تصفية التشغيلات بناءً على الجودة وزمن الاستجابة معاً دون أخطاء SQL.
- [ ] عرض مقارنة واضحة بين معلمات ومقاييس تشغيلين.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/experiment_tracker.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك استغلال `self.list_runs(exp_name)` مباشرة داخل `filter_runs`:
   ```python
   return [
       s for s in self.list_runs(exp_name)
       if s.metrics.get("f1_score", 0.0) >= min_f1
       and s.metrics.get("p95_latency_ms", float("inf")) <= max_p95_ms
   ]
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
