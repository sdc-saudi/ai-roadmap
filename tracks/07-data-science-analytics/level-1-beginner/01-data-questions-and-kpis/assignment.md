# الواجب الخفيف — `Data questions and KPIs` | صياغة أسئلة البيانات ومؤشرات الأداء (KPIs)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** توسيع شجرة المؤشرات لإضافة `churn_rate` ومقارنة حساسيته على الإيراد مقابل تحسين معدل التفعيل.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/kpi_tree_builder.py`](examples/kpi_tree_builder.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف الحقل `monthly_churn_rate: float = 0.05` إلى `FunnelState` واحسب `retained_mrr_sar = net_mrr * (1.0 - state.monthly_churn_rate)`.
3. **الخطوة 3:** أضف سيناريو ثالثاً باسم `retention_fix` يخفض `monthly_churn_rate` من `0.05` إلى `0.02` ويحافظ على `refund_rate <= 0.04`.
4. **الخطوة 4:** تحقق عبر `assert` من أن كل `KPISpec` تمر عبر `validate_smart()` وأن السيناريو الجديد يرفع `retained_mrr_sar` دون كسر المؤشر الوقائي.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] احتساب `retained_mrr_sar` بدقة داخل `compute_kpi_tree()`.
- [ ] رفض أي `KPISpec` بدون `owner` أو بنوع مخالف لقيم `leading/lagging`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/kpi_tree_builder.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لإضافة احتساب الاحتفاظ داخل `compute_kpi_tree()`:
   ```python
   retained_mrr = net_mrr * (1.0 - state.monthly_churn_rate)
   ```
2. راقب الفارق المئوي بين تحسين `activation_rate` بنسبة 7 نقاط مئوية وخفض `churn_rate` بنسبة 3 نقاط مئوية.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
