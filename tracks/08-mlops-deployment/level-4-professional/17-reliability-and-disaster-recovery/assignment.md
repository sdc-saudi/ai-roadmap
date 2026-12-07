# الواجب الخفيف — `Reliability and disaster recovery` | الاعتمادية والتعافي من الكوارث

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة قاعدة تجميد الإطلاقات (`Release Freeze`) عند استنفاد ميزانية الأخطاء الشهرية واختبار سيناريو تعطل متعدد المناطق.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) وراجع مخرجات Failover وحساب Burn Rate وتراجع الكناري.
2. **الخطوة 2:** أنشئ دالة `release_freeze_check(monthly_budget_consumed_pct)` تمنع أي إطلاق ميزة جديدة (`allowed=False`) إذا بلغ الاستهلاك `>= 100%`.
3. **الخطوة 3:** أضف منطقة ثالثة (`us-east-1` بمعاملَي `replication_lag_s=15.0` و`failover_switch_s=45.0`) واختبر سيناريو تعطل المنطقتين الأوليين؛ تحقق من أن النظام ينتقل إلى `us-east-1` مع تسجيل `dr_sla_met=False` لأن `RTO/RPO` تجاوزا الحد.
4. **الخطوة 4:** اختبر تمرين كناري ناجح (`[(5, 0.004, 120.0), (25, 0.006, 135.0), (100, 0.007, 150.0)]`) وتأكد من بلوغ `final_canary_pct=100` و`rolled_back=False`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] كشف عدم التوافق مع اتفاقية `RTO/RPO` عند اللجوء لمنطقة بعيدة زمنياً.
- [ ] تجميد الإطلاقات آلياً عند نفاد ميزانية الأخطاء.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/reliability_dr_simulator.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف حساب نسبة التوفر الشهرية الفعلية (`availability_pct = 100 * (1 - downtime_minutes / 43200)`) ومقارنتها بهدف `99.9%`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. الدالة `simulate_multi_region_failover` تبحث بالترتيب عن أول منطقة سليمة وتتحقق من `rto_ok and rpo_ok`.
2. في `release_freeze_check`: أرجع `{"freeze_active": True, "allowed": False}` متى ما تجاوز الاستهلاك `100.0`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
