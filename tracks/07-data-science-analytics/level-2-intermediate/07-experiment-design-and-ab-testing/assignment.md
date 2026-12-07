# الواجب الخفيف — `Experiment design and A/B testing` | تصميم التجارب واختبارات A/B

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إنشاء جدول يوضح تأثير تغيير `MDE` (`1%`, `1.5%`, `2%`, `3%`) على حجم العينة وعدد الأيام.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/ab_power_and_srm.py`](examples/ab_power_and_srm.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `mde_sensitivity_table(p_baseline, daily_users, mde_list)` تطبع لكل `MDE` حجم العينة للمجموعة وعدد الأيام المطلوبة.
3. **الخطوة 3:** أضف فحصاً يتحقق من أن خفض `MDE` إلى النصف يتطلب نحو `4×` حجم عينة أكبر تقريباً.
4. **الخطوة 4:** اختبر `check_srm_chi2` على تقسيم `70/30` (`expected_ratio_control=0.7`) بعينة `7,050` و`2,950`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] صحة قاعدة `4×` التقريبية عند تقليص `MDE` من `2%` إلى `1%`.
- [ ] نجاح `check_srm_chi2` لتقسيم `70/30` سليم دون إنذار كاذب.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ab_power_and_srm.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استدعِ `sample_size_two_proportions(p_baseline, mde)` داخل حلقة على `[0.01, 0.015, 0.02, 0.03]`.
2. للتحقق من التقسيم غير المتكافئ `70/30`: مرّر `expected_ratio_control=0.7`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
