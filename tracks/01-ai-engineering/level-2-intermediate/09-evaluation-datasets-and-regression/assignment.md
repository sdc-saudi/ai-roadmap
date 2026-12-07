# الواجب الخفيف — `Evaluation datasets and regression` | مجموعات التقييم واختبارات التراجع

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** توسيع مجموعة التقييم الذهبية واختبار بوابة التراجع (`Regression Gate`) على إصدار متراجع متعمّد.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) ولاحظ كيف تحسّن `MRR` و`Recall@K` في `v2` مقارنة بالإصدار `v1`.
2. **الخطوة 2:** أضف حالتي تقييم جديدتين إلى `golden`: واحدة لاسترجاع متعدد المصادر (`2 doc_ids`) وأخرى حالة امتناع جديدة (`must_abstain=True`).
3. **الخطوة 3:** أضف قاعدة إضافية في `check_regression_gate()` ترفض أي إصدار جديد يقل فيه `Recall@K` عن `0.85` حتى لو تساوى مع الإصدار السابق.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] حساب `Hit@K` و`Recall@K` و`MRR` يتم بدقة دون قسمة على الصفر عند خلو القوائم.
- [ ] بوابة التراجع تمنع اعتماد أي إصدار يُخِلّ بمقياس `MRR` أو `Abstention Accuracy` أو الحد الأدنى لمقياس `Recall@K`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/rag_eval_harness.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لإضافة شرط الحد الأدنى داخل `check_regression_gate`:
   ```python
   if candidate.recall_at_k < 0.85:
       reasons.append(f"Recall@K below minimum threshold 0.85 ({candidate.recall_at_k})")
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
