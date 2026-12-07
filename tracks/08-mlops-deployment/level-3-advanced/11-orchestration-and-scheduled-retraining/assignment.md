# الواجب الخفيف — `Orchestration and scheduled retraining` | التنسيق وإعادة التدريب المجدول

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** توسيع خط إعادة التدريب ببوابة تقييم صارمة تمنع الترقية إذا تراجعت الدقة، مع اختبار تخطي المهام اللاحقة تلقائياً عند الفشل.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/retraining_dag_orchestrator.py`](examples/retraining_dag_orchestrator.py) وراقب ترتيب المهام وتعافي `extract_features` بعد المحاولة الأولى.
2. **الخطوة 2:** عدّل دالة `evaluate_gate` لترفع خطأ `RuntimeError("Model regression blocked")` إذا كان `candidate_f1 < prod_f1` بدلاً من مجرد إرجاع `promoted=False`.
3. **الخطوة 3:** مرّر `prod_f1=0.95` في `dag.run(...)` وتحقق من أن حالة `evaluate_gate` تصبح `"FAILED"` وأن `register_model` تصبح `"SKIPPED"` تلقائياً.
4. **الخطوة 4:** أضف شرطاً في `should_trigger_retraining` يرفض التشغيل التلقائي (`trigger=False`) أثناء نافذة التجميد (`freeze_window=True`) إلا عند حدوث `drift_detected=True`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] عدم ترقية أو تسجيل أي نموذج عند فشل بوابة الجودة (`register_model == "SKIPPED"`).
- [ ] عمل `DAGOrchestrator` مع كشف الدورات (`Cycle Detection`) وإعادة المحاولة بنجاح.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/retraining_dag_orchestrator.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف أولوية تنفيذ للمهام (`priority: int`) بحيث يُقدّم طابور التنفيذ المهمة ذات الأولوية الأعلى عند جاهزية أكثر من مهمة في وقت واحد.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. في `evaluate_gate`:
   ```python
   if float(cand["candidate_f1"]) < prod_f1:
       raise RuntimeError("Model regression blocked")
   ```
2. يتحقق `DAGOrchestrator.run()` من حالة الاعتماديات قبل كل مهمة ويضع `"SKIPPED"` عند تعثر أي مهمة أب.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
