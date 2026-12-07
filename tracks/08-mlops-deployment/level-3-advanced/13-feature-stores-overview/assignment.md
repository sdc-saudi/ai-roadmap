# الواجب الخفيف — `Feature stores overview` | مدخل إلى مخازن الخصائص (Feature Stores)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** إضافة فحص التكافؤ (`Parity Check`) بين المخزن غير المتصل والمتصل، وإرجاع قيمة افتراضية آمنة عند انتهاء مدة الصلاحية (`TTL`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) وتأكد من أن `point_in_time_join` عند `label_ts=300` يرجع `150.0` وليس القيمة المستقبلية `980.0`.
2. **الخطوة 2:** أضف دالة `verify_parity(entity_id, feature_name, eval_ts)` تقارن القيمة العائدة من `point_in_time_join` عند `eval_ts` مع قيمة `online_feature_values`، وترجع `True` عند التطابق.
3. **الخطوة 3:** حدّث `get_online_features` لتقبل معاملاً اختيارياً `fallback_defaults: dict[str, float]` تُستبدل به أي قيمة متقادمة (`stale=True`) مع وسم `"used_fallback": True`.
4. **الخطوة 4:** اختبر السيناريو عند `now_ts=1200` وتأكد من تفعيل القيمة الافتراضية الآمنة للخاصية `spend_7d`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استعلام `As-Of` يعزل أي أحداث مستقبلية (`event_ts > label_ts`).
- [ ] تفعيل القيم الافتراضية عند تجاوز `TTL` دون تمرير قيم متقادمة للنموذج.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/sqlite_feature_store.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف حساب نسبة الخصائص المتقادمة (`staleness_rate`) عبر دفعة استعلامات وأصدر تنبيهاً إذا تجاوزت `5%`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. في `verify_parity`: استعلم عن السجل الأحدث في `offline_feature_history` حتى `eval_ts` وقارنه بقيمة `online_feature_values` عندما يكون `online.event_ts <= eval_ts`.
2. عند استخدام `fallback_defaults`، أبقِ الحقل `"stale": True` في السجل لتعلم المراقبة بتوقف خط التحديث.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
