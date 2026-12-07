# الواجب الخفيف — `Linux and CLI for deployment` | أساسيات لينكس وسطر الأوامر للنشر

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** توسيع أداة تشخيص لينكس للتحقق من مساحة القرص المتاحة ومنع تسريب القيم الحساسة في السجلات.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/linux_deploy_diag.py`](examples/linux_deploy_diag.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) ولاحظ الفرق بين مخرجات `prod-node-01` و`staging-broken-02`.
2. **الخطوة 2:** أضف الحقل `free_disk_gb: float = 20.0` إلى `HostSnapshot`، وأنشئ دالة `check_disk_space(snapshot, min_free_gb=5.0)` تضيف خطأً إذا قلت المساحة المتاحة عن `5.0 GB`.
3. **الخطوة 3:** استدعِ `check_disk_space` داخل `run_diagnostic()` وتحقق من فشل الخادم برمز خروج `1` عند تمرير `free_disk_gb=1.8`.
4. **الخطوة 4:** أضف حالة اختبار تتحقق من أن `redact_env_value("DB_PASSWORD", "pass123")` تُرجع `"***REDACTED***"`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يرفض التشخيص أي خادم تقل مساحته الحرة عن `5.0 GB` برمز خروج `1`.
- [ ] تبقى جميع المتغيرات الحساسة (`KEY`, `SECRET`, `TOKEN`, `PASSWORD`) محجوبة عن المخرجات.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/linux_deploy_diag.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك إضافة الحقل الجديد إلى `HostSnapshot` بقيمة افتراضية حتى لا تنكسر الكائنات الحالية:
   ```python
   free_disk_gb: float = 20.0
   ```
2. داخل `check_disk_space`:
   ```python
   if snapshot.free_disk_gb < min_free_gb:
       return [f"Insufficient free disk space: {snapshot.free_disk_gb:.1f} GB < {min_free_gb:.1f} GB"]
   return []
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
