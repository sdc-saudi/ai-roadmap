# الواجب الخفيف — `Production evaluation and incident response` | التقييم الإنتاجي والاستجابة للحوادث

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة كاشف جديد لتوقف الامتناع (ظهور هلوسة على أسئلة خارج النطاق) وتحويل الحادث لاختبار تراجع دائم.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/incident_monitor_and_runbook.py`](examples/incident_monitor_and_runbook.py) وتفحّص كيف أطلق تنبيهات `SEV1` و`SEV2` وولّد `REG-INC-2`.
2. **الخطوة 2:** أضف حقلاً منطقياً `citation_valid: bool = True` إلى `ProdEvent`، وأنشئ تنبيهاً من مستوى `SEV1` باسم `BROKEN_CITATIONS` إذا ظهرت أي حالة `citation_valid=False` داخل النافذة.
3. **الخطوة 3:** ولّد حالة `REG-...` لطلب يحتوي على استشهاد مكسور وتحقق من وجودها في المخرجات.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] النافذة السليمة تعيد قائمة تنبيهات فارغة `[]`.
- [ ] ظهور `citation_valid=False` يرفع فوراً تنبيه `SEV1` مع إجراء التخفيف الموصى به.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/incident_monitor_and_runbook.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. داخل `evaluate_window`:
   ```python
   if any(not e.citation_valid for e in events):
       alerts.append(Alert("SEV1", "BROKEN_CITATIONS", "Invalid citation emitted", "Enable strict citation guard."))
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
