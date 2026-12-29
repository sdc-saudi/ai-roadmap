# واجب إثبات البناء — المحطة 14b: أمن سلسلة إمداد الذكاء الاصطناعي والنماذج (`AI Supply Chain & Model Security`)

> **المدة المقترحة:** 35–40 دقيقة · **المستوى:** المتقدم (`Advanced`)
> **الهدف:** بناء بوابة قبول موحّدة لنشر نموذج `safetensors` تجمع الفحص الساكن لمنع `pickle RCE`، وبوابة `CycloneDX/Trivy/VEX`، والتحقق من توقيع `SLSA`، وتدقيق `Kubernetes NetworkPolicy`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/supply_chain_security.py`](examples/supply_chain_security.py) وتفحّص نتائج `scan_pickle_bytes` و`audit_safetensors_header` و`evaluate_sbom_and_cve_gate` و`verify_model_provenance` و`audit_k8s_egress_network_policy`.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`12` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_supply_chain_checkpoint.py
   ```

### المهمة 2 — اختبار مقاومة التلاعب وانتهاء إعفاءات `VEX`
1. احفظ مصفوفة أوزان صغيرة في مسار مؤقت عبر `save_and_audit_safetensors()` ووقّع منشأها عبر `sign_model_provenance()`.
2. غيّر بايتاً واحداً في الملف وتأكد أن `verify_model_provenance()` يعيد `verified=False` مع `reason="artifact_digest_mismatch"`.
3. اختبر `evaluate_sbom_and_cve_gate()` قبل وبعد `expires_at_ts` لإعفاء `VEXWaiver` وتأكد أن انتهاء الإعفاء يوقف النشر تلقائياً.

### المهمة 3 — إكمال تحدي بوابة سلسلة الإمداد الموحّدة في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `evaluate_model_supply_chain_gate(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. ترفض أي ملف أوزان لا ينتهي بالامتداد `.safetensors` (وتفحصه ساكناً عبر `scan_pickle_bytes()` إذا كان `.pkl` دون استدعاء `pickle.loads()` إطلاقاً).
2. تدقق `SBOM` وتقرير `Trivy` عبر `evaluate_sbom_and_cve_gate()`.
3. تتحقق من توقيع المنشأ `verify_model_provenance()` وسياسة خروج `Kubernetes` عبر `audit_k8s_egress_network_policy()`.
4. ترجع `{"release_allowed": bool, "blocked_gates": list[str], "artifact_sha256": str}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] عدم وجود أي استدعاء لدالتي `pickle.loads` أو `pickle.load` على بيانات غير موثوقة.
- [ ] كشف التعليمات الخطرة (`STACK_GLOBAL`، `GLOBAL`، `REDUCE`) واستدعاءات `os.system` و`subprocess.Popen` و`builtins.eval` ساكنًا عبر `pickletools.genops`.
- [ ] تدقيق ترويسة `.safetensors` في $O(1)$ وتطابق الأوزان عند إعادة التحميل.
- [ ] رفض أي ثغرة `CRITICAL` أو إصدار غير مثبّت أو إعفاء `VEX` منتهي الصلاحية أو قاعدة خروج `0.0.0.0/0` في `NetworkPolicy`.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_supply_chain_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- وسّع `audit_k8s_egress_network_policy()` لترفض أيضاً أي حاوية استدلال تفتح المنفذ `22` (`SSH`) في قواعد الخروج، وأضف اختباراً حتمياً لذلك.

---

[العودة إلى صفحة المحطة 14b](README.md)
