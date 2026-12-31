# الواجب التطبيقي — `Post-Training Alignment: SFT, DPO, SimPO & ORPO` | مواءمة التفضيلات وكشف اختراق المكافأة

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** مقارنة حساسية معاملات `beta` و`gamma` و`lambda` في `DPO` و`SimPO` و`ORPO`، وبناء فحص آلي لاكتشاف انزلاق احتمالات الإجابة المختارة (`Likelihood Displacement`) والتملّق العربي.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/post_training_dpo_lab.py`](examples/post_training_dpo_lab.py) وافحص تقارير `DPO` و`SimPO` و`ORPO` ومؤشرات `reward_hacking` (ارتباط الإطالة ومعدل التملّق قبل وبعد المواءمة).
2. **الخطوة 2:** اختبر تأثير رفع معامل `simpo_gamma` من `0.35` إلى `1.5` على خسارة `SimPO` وهامش المكافأة النهائي، وسجّل متى يصبح الهامش المستهدف مبالغاً فيه مقارنة بقيمة `simpo_beta`.
3. **الخطوة 3:** أضف دالة `detect_likelihood_displacement(initial_chosen_lp, final_chosen_lp, final_margin)` تُطلق تحذيراً إذا ارتفع الهامش (`final_margin > 0.5`) بينما انخفض `final_chosen_lp < initial_chosen_lp - 0.5`.
4. **الخطوة 4:** أضف زوج تفضيل عربي جديد يختبر محاولة تملّق حول معلومة تقنية خاطئة، وتأكد من نجاح `tests/test_post_training_dpo_checkpoint.py`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] التحقق من تعقيم محاولات حقن `<|im_end|>` وتوازن حدود `ChatML` وحجب رموز البادئة والسؤال بالقيمة `-100`.
- [ ] هبوط الخسارة بأكثر من `30%` وتوسّع هامش المكافأة ووصول دقة التفضيل إلى `>= 83%` في `DPO` و`SimPO` و`ORPO`.
- [ ] إثبات انخفاض ارتباط الإطالة عند الانتقال من التقييم غير المطبّع إلى التطبيع الطولي وهبوط `post_alignment_sycophancy_flip_rate`.
- [ ] نجاح التشغيل المحلي وبوابة الاختبارات دون أخطاء:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/post_training_dpo_lab.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_post_training_dpo_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- اختبر استبدال أزواج التفضيل ببيانات تحتوي `30%` أزواج معكوسة عشوائياً (`Label Noise`) وقارن استقرار `DPO` مقابل `SimPO` مع تقليص `beta`.

---

[العودة إلى صفحة المحطة](README.md)
