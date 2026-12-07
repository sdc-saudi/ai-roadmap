# الواجب الخفيف — `Scalable serving and autoscaling` | التقديم القابل للتوسع والتوسع التلقائي

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة آلية فصل الحمل (`Load Shedding`) عند امتلاء الطابور لحماية الكمون `p95`، واختبار حدود المعامل `max_replicas`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/autoscaling_serving_simulator.py`](examples/autoscaling_serving_simulator.py) ولاحظ كيف تتدرج النسخ من `2` إلى الذروة ثم تهبط بعد انتهاء مهلة التبريد.
2. **الخطوة 2:** أضف دالة `apply_load_shedding(rps, replicas, replica_rps_cap=40, max_queue_ratio=1.25)` تقبل الطلبات حتى `cap * max_queue_ratio` وترجع `(accepted_rps, shed_rps)` عند الذروة الفائقة.
3. **الخطوة 3:** اختبر موجة ذروة مفاجئة `rps = 700` مع `max_replicas = 12` (قدرة قصوى `480 RPS`) وتأكد من أن الطلبات المقبولة تظل محمية وأن عدد الطلبات المرفوضة بأمان محسوب بدقة (`shed_rps > 0`).
4. **الخطوة 4:** قارن `p95_ms` بوجود فصل الحمل وبدونه عند `rps = 700`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] عدم انهيار الكمون `p95` عند تجاوز السعة القصوى (`max_replicas=12`).
- [ ] احتساب عدد الطلبات المفصولة (`shed_rps`) بدقة وتجنب إسقاط جميع الطلبات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/autoscaling_serving_simulator.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف تأخير تشغيل الحاوية (`cold_start_steps=1`) بحيث لا تدخل النسخ الجديدة في الخدمة إلا في الخطوة التالية لتدرك أهمية التوسع الاستباقي.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. الحد الأقصى المقبول: `limit = int(replicas * replica_rps_cap * max_queue_ratio)`.
2. إذا تجاوز `rps` هذا الحد: `accepted = limit` و`shed = rps - limit`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
