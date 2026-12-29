# واجب إثبات البناء — المحطة 14: الأمن وإدارة الأسرار وهويات التشغيل (`Secrets, PDPL & OIDC`)

> **المدة المقترحة:** 35–40 دقيقة · **المستوى:** المتقدم (`Advanced`)
> **الهدف:** بناء بوابة امتثال متكاملة تجمع التنقيح البنيوي المتكرر للسجلات وبيانات `PDPL` السعودية، والتحقق الصارم من رموز `OIDC`، وتدقيق جاهزية التدوير المزدوج بلا توقف.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/secrets_and_oidc_guard.py`](examples/secrets_and_oidc_guard.py) وتفحّص تقرير `ScrubReport` وتأكد من بقاء المسار `/var/app/models/v1.onnx` ومعرّف `UUID` ومعرّف `OTel` السداسي (`32-hex`) سليمةً تماماً.
2. شغّل حزمة الاختبارات المرجعية وتحقق من نجاح جميع الاختبارات (`13` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_secrets_oidc_checkpoint.py
   ```

### المهمة 2 — التحقق من سياسة `OIDC` وتقييد الفروع
1. أنشئ سياسة `OIDCPolicy` مخصصة تقبل فقط مستودع خدمتك وفرعي `refs/heads/main` و`refs/tags/v1.0.0`.
2. اختبر عبر `mint_oidc_jwt` و`verify_oidc_token` مع ساعة افتراضية حقن ثلاث حالات فشل إلزامية: رمز منتهي الصلاحية، وجمهور خاطئ (`aud`)، ورمز قادم من `refs/pull/15/merge`.

### المهمة 3 — إكمال تحدي بوابة الإطلاق الآمن في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `evaluate_release_security_gate(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تتحقق من رمز `OIDC` عبر `verify_oidc_token()` مقابل السياسة الصارمة.
2. تفحص نص التهيئة عبر `scan_for_secrets()` مع دعم `allowlist` لقيم التوثيق الوهمية فقط.
3. تتحقق من تقرير `DualKeySecretManager.audit_status()` للتأكد من عدم وجود مفتاح متجاوز لعمر التدوير `needs_rotation == False`.
4. ترجع القاموس `{"allowed": bool, "reasons": list[str], "oidc_valid": bool, "leak_count": int}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] بقاء مسارات الملفات ومعرّفات `UUID` و`OTel 32-hex` سليمةً بعد `scrub_telemetry()` (صفر استخدام لإنتروبيا شانون العشوائية).
- [ ] تنقيح مفاتيح `sk-proj-` و`ghp_` و`hf_` و`AKIA` و`Bearer JWT` وبيانات `PDPL` السعودية (`+966`/`05`، الهوية/الإقامة، الآيبان `SA`، البريد الإلكتروني) حتى داخل سلاسل `JSON` المضمنة.
- [ ] رفض `alg: none` والرموز المنتهية وفروع `Fork PR` في `verify_oidc_token()`.
- [ ] نجاح `DualKeySecretManager` في قبول المفتاح النشط ومفتاح المهلة معاً أثناء نافذة التدوير ثم رفض مفتاح المهلة بعد انتهائها أو إلغائه الفوري.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_secrets_oidc_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف فحص `jti` (`Replay Protection`) في طبقة مغلفة فوق `verify_oidc_token()` لحفظ معرّفات الرموز المستهلكة ومنع إعادة استخدام رمز `OIDC` نفسه مرتين خلال نافذة صلاحيته.

---

[العودة إلى صفحة المحطة 14](README.md)
