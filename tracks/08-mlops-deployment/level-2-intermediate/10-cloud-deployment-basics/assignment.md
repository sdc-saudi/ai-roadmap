# الواجب الخفيف — `Cloud deployment basics` | أساسيات النشر السحابي

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة محاكاة الإطلاق التدريجي (`Canary Rollout`: `10% -> 50% -> 100%`) مع إيقاف آلي عند تجاوز نسبة الأخطاء.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/cloud_deploy_sim.py`](examples/cloud_deploy_sim.py) وراجع خطوات `simulate_blue_green` و`simulate_rolling`.
2. **الخطوة 2:** أنشئ دالة `simulate_canary(blue_ver, canary_ver, step_error_rates, max_error_rate=0.02)` تمر عبر مراحل الوزن `[10, 50, 100]` وتفحص معدل الخطأ عند كل مرحلة.
3. **الخطوة 3:** إذا تجاوزت نسبة الخطأ في أي مرحلة `0.02`، أعد كل الزيارات فوراً إلى `blue_ver` واجعل `rolled_back=True`.
4. **الخطوة 4:** اختبر عبر `assert` نجاح السيناريو السليم (`[0.005, 0.006, 0.005]`) وتراجع السيناريو المعطوب (`[0.045, 0.01, 0.01]`) عند المرحلة الأولى (`10%`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إيقاف الإطلاق الكناري فوراً عند مرحلة `10%` قبل تعريض `50%` أو `100%` من المستخدمين.
- [ ] بقاء `dropped_requests == 0` في جميع الحالات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/cloud_deploy_sim.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم حلقة تمر على `zip((10, 50, 100), step_error_rates)`:
   ```python
   for pct, err in zip((10, 50, 100), step_error_rates):
       events.append(f"Canary weight {pct}% -> error_rate={err:.3f}")
       if err > max_error_rate:
           events.append(f"Aborted at {pct}% traffic -> restored 100% to {blue_ver}")
           return RolloutOutcome("canary", blue_ver, 0, True, events)
   return RolloutOutcome("canary", canary_ver, 0, False, events)
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
