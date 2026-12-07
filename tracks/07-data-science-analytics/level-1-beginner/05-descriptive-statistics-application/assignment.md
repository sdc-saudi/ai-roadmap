# الواجب الخفيف — `Descriptive statistics application` | تطبيق الإحصاء الوصفي

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** إضافة دالة توحيد الأوزان (`Direct Standardization`) لحساب المعدل الإجمالي المرجح بأوزان شرائح متساوية (50/50).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/descriptive_stats_and_simpson.py`](examples/descriptive_stats_and_simpson.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `standardized_rates(segments)` تستخدم أوزان شرائح موحدة (`Enterprise=0.5`, `SMB=0.5`) بدلاً من أوزان العينة المشوّهة.
3. **الخطوة 3:** تحقق من أن المعدل المرجح الموحّد يعيد الترتيب الصحيح لصالح الحملة `A`.
4. **الخطوة 4:** أضف مقياس معامل الاختلاف (`CV = std_dev / mean`) إلى مخرجات `summarize_distribution()`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تفوق الحملة `A` على `B` بعد تطبيق الأوزان الموحدة (`standardized_rates['A'] > standardized_rates['B']`).
- [ ] عودة `cv` كقيمة عشرية دقيقة ضمن `summarize_distribution()`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/descriptive_stats_and_simpson.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. للمعدل الموحّد: `0.5 * enterprise_rate + 0.5 * smb_rate`.
2. في `simpsons_paradox_demo()`، تحصل `A` على `0.5*80 + 0.5*45 = 62.5%` مقابل `B` التي تحصل على `0.5*70 + 0.5*40 = 55.0%`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
