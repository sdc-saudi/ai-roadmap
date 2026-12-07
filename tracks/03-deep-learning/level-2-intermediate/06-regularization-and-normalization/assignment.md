# الواجب الخفيف — `Regularization and normalization` | التنظيم والتطبيع (Regularization & Normalization)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** توسيع `BatchNorm1D` بإضافة معاملي التعلّم `gamma` و`beta` واختبار أثر `BatchNorm` في وضع التقييم.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/reg_and_norm_lab.py`](examples/reg_and_norm_lab.py) ولاحظ الفارق بين `No Reg` و`L2=0.15`.
2. **الخطوة 2:** أضف مصفوفتي `gamma` (بقيمة ابتدائية `1.0`) و`beta` (بقيمة `0.0`) إلى `BatchNorm1D` بحيث يصبح الخرج `gamma[j] * x_norm + beta[j]`.
3. **الخطوة 3:** مرّر `5` دفعات تدريبية إلى `BatchNorm1D` ثم مرّر عينة مفردة واحدة (`batch_size=1`) مع `training=False` وتحقق من ثبات المخرجات.
4. **الخطوة 4:** اختبر حالة تمرير `drop_prob = 0.9` وتأكد من سلوك `Inverted Dropout` ومقارنته مع `p = 0.1`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تعمل حالة `training=False` على عينة مفردة دون القسمة على صفر لأنها تعتمد على `running_var`.
- [ ] مع `gamma=2.0` و`beta=1.0` يصبح متوسط عمود المخرجات على دفعة التدريب مساوياً للقيمة `1.0` وتباينه `4.0` تقريباً.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/reg_and_norm_lab.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- طبّق `RMSNorm` (المستخدم في نماذج مثل `LLaMA`) وقارن سرعته وعدد عملياته مع `LayerNorm`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تُطبّق `RMSNorm` بدون طرح المتوسط: `x / sqrt(mean(x^2) + eps)` مما يختصر عملية حسابية كاملة.
2. تذكّر أن `BatchNorm` أثناء التقييم لا يحدّث `running_mean` أو `running_var`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
