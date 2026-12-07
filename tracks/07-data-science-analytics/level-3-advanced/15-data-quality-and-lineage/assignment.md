# الواجب الخفيف — `Data quality and lineage` | جودة البيانات وتتبع مصدرها (Lineage)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** إضافة دالة `publish_gate(results)` تمنع نشر اللوحة عند فشل أي اختبار حرج، مع التحقق من خلو رسم `DAG` من الحلقات الدائرية.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/data_contracts_and_lineage.py`](examples/data_contracts_and_lineage.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `assert_acyclic(self)` إلى `LineageDAG` تكتشف وتمنع إضافة دورة مثل `(A -> B -> A)` برفع `ValueError`.
3. **الخطوة 3:** أضف دالة `publish_gate(results)` تعيد `'BLOCK_PUBLISH'` مع أسماء القواعد الفاشلة إذا لم تنجح جميع العقود.
4. **الخطوة 4:** اختبر إضافة حافة دائرية متعمدة وتأكد من رفضها قبل استخدام الرسم.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] نجاح `publish_gate(pass_checks) == 'PUBLISH_APPROVED'` ورفض `fail_checks`.
- [ ] اكتشاف الحلقة الدائرية ورفع `ValueError` فوراً.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/data_contracts_and_lineage.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك كشف الحلقات ببساطة عبر التحقق مما إذا كان `src` موجوداً ضمن `trace_downstream_blast_radius(dst)`!
2. اجمع أسماء القواعد الفاشلة عبر `[c.rule for c in results if not c.passed]`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
