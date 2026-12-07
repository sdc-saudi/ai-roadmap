# الواجب الخفيف — `Permissions and sandboxing` | الصلاحيات والعزل الأمني (Sandboxing)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** إضافة فحص الامتدادات المسموحة للكتابة وحظر نطاقات IPv6 المحلية

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) وتأكد من حجب المحاولات الخطرة الأربع.
2. **الخطوة 2:** حدّث `check_workspace_path` لمنع كتابة ملفات بامتداد `.py` أو `.sh` عند استدعاء أداة `write_report` (السماح بامتدادي `.md` و`.json` فقط).
3. **الخطوة 3:** اختبر تمرير عنوان IPv6 محلي `https://[::1]/admin` إلى دالة `check_url_ssrf` وتأكد من رفضه تلقائياً.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] رفض `write_report` لمسار `scripts/exploit.sh` وقبول `reports/summary.md`.
- [ ] رفض `https://[::1]/admin` بفضل فحص `ip.is_loopback`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/rbac_sandbox_guard.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `PurePosixPath(rel_path).suffix.lower()` لفحص الامتدادات.
2. لاحظ أن `urlparse("https://[::1]/admin").hostname` يرجع `"::1"`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
