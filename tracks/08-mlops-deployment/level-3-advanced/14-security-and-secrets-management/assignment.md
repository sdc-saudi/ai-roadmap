# الواجب الخفيف — `Security and secrets management` | الأمن وإدارة الأسرار والمفاتيح

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** إضافة كشف رموز `JWT` في ماسح الأسرار وبناء حارس CI يوقف الدمج عند وجود سر مكشوف أو مفتاح متجاوز لعمر التدوير.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/secrets_and_redaction_guard.py`](examples/secrets_and_redaction_guard.py) وتفحص نتائج الكشف والتنقيح.
2. **الخطوة 2:** أضف قاعدة في `SECRET_PATTERNS` لاكتشاف رموز `JWT` التي تبدأ بـ `eyJ` وتحتوي ثلاثة أجزاء مفصولة بنقطة (`eyJ... . ... . ...`).
3. **الخطوة 3:** أنشئ دالة `ci_security_gate(repo_text, vault, now)` ترجع `{"allowed": False, "reasons": [...]}` إذا وُجدت أسرار في الكود أو أسرار منتهية الصلاحية في `vault`.
4. **الخطوة 4:** اختبر البوابة بنص آمن ونص يحتوي رمز `JWT` وتأكد من حجب الحالة الثانية.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اكتشاف وتنقيح رموز `JWT` تلقائياً ضمن السجلات.
- [ ] منع النشر عبر `ci_security_gate` عند وجود أي مفتاح منتهي التدوير أو سر مسرّب.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/secrets_and_redaction_guard.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف ميزة `allowlist` لتجاهل قيم التوثيق الوهمية مثل `sk-example-placeholder` دون تجاهل المفاتيح الحقيقية.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. نمط JWT المبسط: `re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")`.
2. في `ci_security_gate`: ادمج نتيجتي `scan_for_secrets(repo_text)` و`vault.audit_rotation(now)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
