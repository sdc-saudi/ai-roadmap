# الواجب الخفيف — `Dataset splits and leakage` | تقسيم البيانات ومنع تسرب البيانات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** منع تسرب الجوار الزمني عبر إضافة فاصل حظر (`embargo_days`) بين نهاية التدريب وبداية التحقق.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/leakage_safe_splitter.py`](examples/leakage_safe_splitter.py) وتتبع مخرجات التداخل بين التقسيمين.
2. **الخطوة 2:** أنشئ دالة `temporal_split_with_embargo(records, embargo_days=3)` تستبعد من `val` أي سجل يقع ضمن `embargo_days` بعد `max_train_day`.
3. **الخطوة 3:** مرّر المخرجات إلى `assert_leakage_free(..., check_groups=False, check_time=True)` وتحقق من تحقق الفجوة الزمنية.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يكون `min(r.day for r in val) >= max(r.day for r in train) + embargo_days`.
- [ ] تنجح جميع الفحوصات في `examples/leakage_safe_splitter.py` دون استثناءات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/leakage_safe_splitter.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. رتّب السجلات تصاعدياً حسب `r.day` أولاً، ثم احسب `cutoff_day = train[-1].day` وصفِّ `val` بشرط `r.day >= cutoff_day + embargo_days`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
