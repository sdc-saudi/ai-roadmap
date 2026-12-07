# الواجب الخفيف — `Reliability and load testing` | الاعتمادية واختبارات التحمل

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** تحديد نقطة اختناق `Concurrency` التي تكسر هدف `p95`، والتحقق من دقة حساب الرتب المئوية.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py) ولاحظ كيف فشل التقرير الثاني في اجتياز SLO عند ارتفاع نسبة الأخطاء إلى `10%`.
2. **الخطوة 2:** اختبر `run_load_test` مع `total_requests=60` عند قيمتي `concurrency=2` و`concurrency=10` وقارن بين `RPS` و`p95_ms`.
3. **الخطوة 3:** أضف إلى `SLOConfig` حداً أقصى لـ `max_p99_ms=120.0` وتأكد من شموله في قرار `slo_passed`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] التحقق من أن `p50 <= p95 <= p99` دائماً.
- [ ] تضمين `max_p99_ms` في التحقق من `slo_passed`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/load_and_slo_tester.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف الحقل إلى `SLOConfig`:
   ```python
   max_p99_ms: float = 120.0
   ```
   ثم أضف `and (p99 <= slo.max_p99_ms)` إلى شرط `passed`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
