# الواجب الخفيف — `Problem framing & ML workflow` | صياغة المشكلة وسير عمل تعلّم الآلة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** توسيع مدقق صياغة المشكلة لاكتشاف الأعمدة الفارغة وبناء خط أساس مطوّر يقارن بمقياس `F1`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/ml_workflow_framing.py`](examples/ml_workflow_framing.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) ولاحظ الفارق بين القاعدة الاستدلالية والمصنّف الخطي.
2. **الخطوة 2:** عدّل `validate_problem_spec` بحيث يرفض أيضاً أي مواصفة تكون فيها `candidate_features` فارغة.
3. **الخطوة 3:** أنشئ نسخة جديدة باسم `strict_heuristic_predict` تضيف شرط `courier_load >= 5` إلى القاعدة الأساسية واحسب تغيّر `Precision` و`Recall` و`F1`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تُرجع `validate_problem_spec` رسالة خطأ واضحة إذا كانت قائمة الخصائص فارغة.
- [ ] تظل نتيجة المصنّف المتعلّم أعلى من القاعدة المطوّرة على مقياس `F1`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ml_workflow_framing.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف التحقق `if not spec.candidate_features: issues.append("candidate_features must not be empty.")`.
2. استخدم دالة `f1_score_binary(y_true, preds)` الجاهزة لطباعة المقارنة.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
