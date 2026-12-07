# الواجب الخفيف — `Dashboard design and BI` | تصميم لوحات المؤشرات وذكاء الأعمال (BI)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** توسيع محرك لوحة ذكاء الأعمال (`BI`) لحساب نسبة تحقق الهدف (`Attainment %`) وبناء جدول التفصيل حسب القناة (`channel`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/bi_kpi_dashboard_engine.py`](examples/bi_kpi_dashboard_engine.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `attainment_pct()` إلى `KPICard` بحيث تعيد `(actual / target) * 100` (أو `(target / actual) * 100` للمؤشرات الأقل أفضل).
3. **الخطوة 3:** أضف دالة `build_channel_slice_table(rows)` تجمّع البيانات حسب `channel` وتحسب `arpu_sar` و`churn_pct`.
4. **الخطوة 4:** أضف اختباراً يتحقق من رفض `validate_executive_layout` عند تمرير `6` بطاقات في الصف التنفيذي.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] فشل `validate_executive_layout` بإطلاق `ValueError` عند تجاوز `5` بطاقات.
- [ ] تطابق مجموع `active_accounts` في جدول القنوات مع `1420`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/bi_kpi_dashboard_engine.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك توحيد منطق التجميع عبر تمرير اسم العمود `group_by: str` لدالة واحدة بدل تكرار الكود.
2. لاختبار الرفض استخدم `try ... except ValueError:`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
