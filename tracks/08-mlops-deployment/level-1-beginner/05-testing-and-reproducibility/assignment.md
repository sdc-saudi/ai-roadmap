# الواجب الخفيف — `Testing and reproducibility` | الاختبارات وقابلية التكرار

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** إضافة اختبار دقة حسب شريحة المنطقة (`Slice Accuracy Gate`) إلى هرم اختبارات تعلّم الآلة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/ml_test_pyramid.py`](examples/ml_test_pyramid.py) وراجع خطوات التحقق من البيانات والسلوك وبصمة `SHA-256`.
2. **الخطوة 2:** أنشئ دالة `evaluate_slice_accuracy(model, rows, region, min_acc=0.80)` تحسب دقة التنبؤ لصفوف منطقة محددة (`"riyadh-1"` و`"jeddah-1"`) باستخدام عتبة `0.5`.
3. **الخطوة 3:** استدعِ `evaluate_slice_accuracy` داخل `run_test_pyramid()` وتحقق عبر `assert` من نجاح الشريحتين فوق العتبة المطلوبة.
4. **الخطوة 4:** أضف فحصاً سلبياً يتأكد من رفع `AssertionError` إذا كانت عتبة الدقة غير متحققة (`min_acc=1.01`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] التحقق من دقة الشرائح الجغرافية (`riyadh-1` و`jeddah-1`) دون تراجع في أي شريحة.
- [ ] بقاء تطابق بصمة `SHA-256` عند ثبات البذرة `42` واختلافها عند تغيير البذرة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ml_test_pyramid.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. احسب الدقة على الشريحة:
   ```python
   subset = [r for r in rows if r.region == region]
   correct = sum(1 for r in subset if (model.predict_proba(r) >= 0.5) == bool(r.label))
   acc = correct / len(subset)
   assert acc >= min_acc, f"Slice {region} accuracy {acc:.2f} < {min_acc:.2f}"
   return acc
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
