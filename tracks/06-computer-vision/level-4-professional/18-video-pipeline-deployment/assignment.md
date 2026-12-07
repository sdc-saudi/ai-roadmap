# الواجب الخفيف — `Video pipeline deployment` | نشر خطوط معالجة الفيديو

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** مقارنة `drop_oldest=True` مقابل `drop_oldest=False` (`drop_newest`) وإضافة `mean_e2e_lag_ms` إلى التقرير.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/bounded_video_pipeline.py`](examples/bounded_video_pipeline.py) وسجّل `max_e2e_lag_ms` لكل من الوضعين.
2. **الخطوة 2:** عدّل `simulate_video_queue_policy` لتعيد أيضاً الحقلين `mean_e2e_lag_ms` و`last_processed_frame_id`.
3. **الخطوة 3:** أضف استدعاءً ثالثاً باستخدام `max_queue_size=2, drop_oldest=False` (`drop_newest`) وقارن `last_processed_frame_id` و`mean_e2e_lag_ms`.
4. **الخطوة 4:** تحقّق أن `drop_oldest=True` يعالج الإطار الأحدث (`frame_id=29`) بينما يفوّته وضع `drop_newest` عند ازدحام الرتل.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] احتساب `mean_e2e_lag_ms` بدقة وبقاء قيمتها أقل في وضع `bounded_2_drop_oldest` مقارنة بسياسة `unbounded_fifo`.
- [ ] إثبات أن `drop_oldest=True` يلتقط الإطار الأخير في السلسلة بتأخير أقل من `drop_newest`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/bounded_video_pipeline.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك إضافة `"mean_e2e_lag_ms": round(sum(lags_ms) / len(lags_ms), 2)` و`"last_processed_frame_id": processed_ids[-1]` في القاموس المُعاد.
2. في وضع `drop_oldest=False` يتم رفض الإطار الجديد القادم من الكاميرا عند امتلاء الرتل، فينقطع آخر إطار مهم لحظة الذروة.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
