# الواجب التطبيقي — `Generation Evaluation` | تقييم التوليد العربي ومعايرة `LLM-as-a-Judge` و`Bradley-Terry`

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** بناء بوابة قبول آلية (`evaluate_release_gate`) تجمع بين `chrF++` وكشف الانهيار التكراري (`distinct-2`) ومعايرة `Cohen's kappa` وعدم تداخل فترات ثقة `Bradley-Terry Elo`.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/generation_eval_harness.py`](examples/generation_eval_harness.py) وافحص فجوة `chrF++` مقابل `BLEU` على الجمل العربية (`AR-1` حتى `AR-4`)، وقيم `distinct-2` في حالة الانهيار التكراري.
2. **الخطوة 2:** أنشئ دالة `passes_generation_release_gate(report)` تتحقق من أربعة شروط إنتاجية مجتمعة:
   - `report.morph_paraphrase_metrics.chrf_pp >= 65.0` و`degeneration_flagged_cases == 0`.
   - `report.judge_audit.calibrated_swap_consistency == 1.0` و`calibrated_cohen_kappa >= 0.80`.
   - انخفاض القيمة المطلقة لتحيّز الإطالة (`abs(calibrated_verbosity_spearman_r) < abs(raw_verbosity_spearman_r)`).
   - تفوّق النموذج الأول في لوحة `Bradley-Terry` على النموذج الأخير بفترتي ثقة غير متداخلتين (`top.elo_ci_low > bottom.elo_ci_high`).
3. **الخطوة 3:** اختبر إضافة زوج تقييم جديد باللغة العربية يضع إجابة دقيقة موجزة في الخانة `B` وإجابة إنشائية مطوّلة في الخانة `A`، وتأكد من ثبات حكم النظام المعاير بعد التبديل.
4. **الخطوة 4:** تحقّق من نجاح بوابة الاختبارات الآلية في `tests/test_generation_eval_checkpoint.py`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] رصد تفوّق `chrF++` على `BLEU` بأكثر من `20` نقطة على الصياغات العربية الصرفية ورصد كل حالات التكرار عبر `distinct-2`.
- [ ] تحسّن تناسق التبديل إلى `1.0` وارتفاع `Cohen's kappa` إلى `>= 0.80` بعد معايرة الحاكم.
- [ ] تلاشي تدرّج الإمكان الأعظم (`bt_grad_norm < 1e-5`) واتساق ترتيب `Bradley-Terry Elo` مع القوة الكامنة.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 examples/generation_eval_harness.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 pytest -v tests/test_generation_eval_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- اختبر حساسية عرض فترات ثقة `Bradley-Terry Elo` عند خفض `battles_per_pair` من `40` إلى `12`، واحسب متى تتداخل فترتا ثقة المركز الأول والمركز الثاني.

---

[العودة إلى صفحة المحطة](README.md)
