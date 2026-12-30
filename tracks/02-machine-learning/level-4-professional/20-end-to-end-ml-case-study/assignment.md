# الواجب التطبيقي — `End-to-end ML case study` | دراسة حالة شاملة لتعلّم الآلة

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المستوى المحترف (`Professional`)
> **الهدف:** بناء بوابة الترقية الإحصائية في وضع الظل (`@champion` ضد `@challenger`) بدمج فترة الثقة `95%` بالبوتستراب المزدوج وعتبة `10-Quantile PSI` وفجوة `Fairlearn EOD` والتحقق من حجب شريحة الإجهاد المنزاحة.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/e2e_churn_case_study.py`](examples/e2e_churn_case_study.py) مع خيار `--json` ووثّق:
   - فرق الأداء وفترة الثقة `95%` لكل من $\Delta\text{PR-AUC}$ و$\Delta\text{Brier}$ بين `@challenger` و`@champion`.
   - التوفير المالي للعتبة المضبوطة على نافذة `cal` مقابل العتبة الافتراضية `0.50` على مجموعة الاختبار المقفلة.
   - اسم أسوأ شريحة تشغيلية (`worst_slice_name`) ومعدل سلبيتها الكاذبة (`worst_slice_fnr`).
2. **الخطوة 2:** افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة التحدي غير المحلولة (`# TODO`) المسماة `decide_shadow_promotion(...)` لتطبيق:
   - حساب فترة الثقة `95%` بالبوتستراب المزدوج على $\Delta\text{PR-AUC}$ و$\Delta\text{Brier}$.
   - دمج بوابات `ECE` والتغطية التوافقية و`Fairlearn EOD` و`10-Quantile PSI` لإصدار `PROMOTE_CHALLENGER` على الاختبار المقفل و`BLOCK_PROMOTION` عند ارتفاع `PSI >= 0.25`.
3. **الخطوة 3:** أضف ميزة اختبار إجهاد مخصصة بتحريك `payment_delay_days` فقط بمقدار `+10` أيام على عينة الاختبار، ثم قِس ارتفاع `10-Quantile PSI` وإحصائية `scipy.stats.ks_2samp` وتحقق من أن بوابة الظل تحجب الترقية فوراً.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] التحقق البرمجي من `entity_disjoint_verified == True` و`temporal_order_verified == True`.
- [ ] بقاء خطأ الجمعية في `shap.TreeExplainer` أقل من `1e-5` وتحقق التغطية التوافقية `>= 0.85`.
- [ ] نجاح بوابة الظل في ترقية `@challenger` على الاختبار المقفل (`PROMOTE_CHALLENGER`) وحجب شريحة الإجهاد المنزاحة (`BLOCK_PROMOTION`).
- [ ] عدم ظهور أي مجلد `mlruns/` أو ملف `mlflow.db` في جذر المستودع أو داخل مجلد المحطة.
- [ ] اجتياز بوابة الاختبارات الكاملة دون أخطاء أو تحذيرات:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_e2e_case_study_checkpoint.py
  ```

---

<details>
<summary>تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استدعِ `case_mod.paired_bootstrap_deltas(y_test, probs_champ, probs_chall, n_bootstrap=300, seed=42)` ثم تحقّق من `pr_ci.ci_low > 0.0` و`brier_ci.ci_high < 0.0`.
2. استخدم `case_mod.compute_psi_10_quantile(ref_vals, shifted_vals)` مع `scipy.stats.ks_2samp(ref_vals, shifted_vals, method="auto")` للتحقق من انحراف أي ميزة عددية بأمان حتى عند وجود قيم متكررة كثيرة.

</details>

---

[العودة إلى صفحة المحطة](README.md)
