# الواجب الخفيف — `Model registry and pipelines` | سجل النماذج وخطوط التشغيل

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة حارس جودة `eval_f1 >= 0.85` ومؤشر `@shadow` داخل `ModelRegistry`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/model_registry_fsm.py`](examples/model_registry_fsm.py) وتتبع سجل التدقيق (`audit_log`).
2. **الخطوة 2:** أضف فحصاً داخل `transition()` عند الانتقال إلى `Production` يرفض الترقية إذا كان `approval.eval_f1 < 0.85`.
3. **الخطوة 3:** أضف دالة `assign_shadow(name, version)` تسمح بتعيين أي نسخة في حالة `Staging` إلى المؤشر `@shadow` لاختبارها صامتاً بالتوازي مع `@champion`.
4. **الخطوة 4:** تحقق عبر `assert` من رفض ترقية نموذج بدرجة `eval_f1=0.79` ومن إمكانية قراءة `@shadow` عبر `resolve_alias()`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض أي ترقية إلى الإنتاج دون تحقيق حد الجودة الأدنى `0.85`.
- [ ] عمل المؤشر `@shadow` لنسخ `Staging` دون التأثير على `@champion`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/model_registry_fsm.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف شرط `eval_f1`:
   ```python
   if approval.eval_f1 < 0.85:
       raise PermissionError(f"eval_f1 {approval.eval_f1:.3f} below production gate 0.85")
   ```
2. في `assign_shadow(self, name, version)`: تأكد أن `self.versions[(name, version)].stage == "Staging"` قبل تحديث `self.aliases[name]["@shadow"] = version`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
