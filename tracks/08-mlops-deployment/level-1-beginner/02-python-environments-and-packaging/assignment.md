# الواجب الخفيف — `Python environments and packaging` | بيئات بايثون وتحزيم الحزم

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** دعم عامل الاستبعاد `!=` في محلل الإصدارات واكتشاف القيود المفتوحة بدون سقف أعلى.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/pkg_env_resolver.py`](examples/pkg_env_resolver.py) وتتبع كيف يكتشف `verify_pyproject` و`detect_lock_conflicts` الأخطاء.
2. **الخطوة 2:** عدّل دالة `satisfies_single()` في [`examples/pkg_env_resolver.py`](examples/pkg_env_resolver.py) لدعم العامل `!=` (مثل `!=2.9.1`) بحيث يُرفض الإصدار المستبعد.
3. **الخطوة 3:** حدّث `verify_pyproject()` لتُسجّل ملاحظة إذا احتوى القيد على `>=` دون وجود سقف أعلى `<` أو `<=`.
4. **الخطوة 4:** أضف فحص `assert` يثبت رفض `2.9.1` مع القيد `~=2.9.0,!=2.9.1` وقبول `2.9.2`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] دعم معامل `!=` بدقة داخل `satisfies_single()`.
- [ ] اكتشاف القيود غير المسقوفة التي تستخدم `>=` فقط في `pyproject.toml`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/pkg_env_resolver.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. أضف `"!="` إلى قائمة المعاملات في `satisfies_single`:
   ```python
   for op in ("==", "!=", ">=", "<=", ">", "<"):
       if spec.startswith(op):
           ...
           "!=": version != target,
   ```
2. للتحقق من عدم وجود سقف أعلى: `if ">=" in expr and "<" not in expr and "==" not in expr:`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
