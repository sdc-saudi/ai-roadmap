# الواجب التطبيقي — `Privacy and vision safety` | الخصوصية وسلامة أنظمة الرؤية

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Level 4: Professional`)  
> **الهدف:** استكمال ورقة دراسة الحالة الفارغة [`worksheet.md`](worksheet.md) استناداً إلى قياسات [`examples/vision_privacy_auditor.py`](examples/vision_privacy_auditor.py)؛ ثم اختبار كشف التلاعب ببيان المصدر `C2PA` وإضافة فحص فشل الإقامة السحابية خارج المملكة.

---

## المطلوب تنفيذه (`Tasks`)

1. **الخطوة 1 — استخراج الأدلة وتعبئة ورقة القرار:** شغّل المدقّق على ملفات التعريف الثلاثة (`--all-profiles` و`--json`) واملأ جميع الجداول الفارغة وقوائم التحقق والقرار التنفيذي في [`worksheet.md`](worksheet.md).
2. **الخطوة 2 — اختبار كشف التلاعب بالأصل البصري (`C2PA Tamper Test`):** أنشئ بيان مصدر صالحاً عبر `build_c2pa_manifest(asset_bytes)`؛ ثم عدّل بايتاً واحداً في الصورة المصدّرة قبل استدعاء `verify_c2pa_provenance_manifest` وتحقق من تحوّل `hard_binding_verified` إلى `False` ورصد المخالفة في `issues`.
3. **الخطوة 3 — اختبار مقارنة الطمس الصلب مقابل البكسلة:** شغّل `audit_redaction_and_depixelation` على تدفق الكاميرات بكلٍّ من `"naive_pixelation_8x8"` و`"solid_fill"` و`"heavy_blur_plus_noise"`؛ وسجّل فرق `reid_top1_attack_accuracy` و`mean_max_template_ncc`.
4. **الخطوة 4 — فحص بوابة الطرفية (`CLI Exit Codes`):** شغّل المدقّق عبر الطرفية وتأكد أن `mallvision_v2_prod` يُرجع رمز الخروج `0` بينما يُرجع كلٌّ من `mallvision_v1_draft` و`scraped_face_db_prohibited` رمز الخروج `1`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] استكمال جميع الخانات الفارغة وقوائم التحقق في [`worksheet.md`](worksheet.md) بأرقام القياس الفعلية.
- [ ] إثبات فشل بكسلة `8x8` أمام هجوم مطابقة القوالب المصغّرة مقارنةً بالطمس غير العكوس.
- [ ] التحقق من عمل بوابة `pytest` والطرفية بنجاح:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_privacy_auditor.py --all-profiles
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_vision_privacy_safety_checkpoint.py
```

---

<details>
<summary>تلميحات هندسية مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تذكّر أن أي كاشف يفشل في التقاط وجه أو لوحة في الزوايا المظلمة (`missed_pii_false_negatives > 0`) يسرّب البيانات الشخصية الخام بغض النظر عن قوة خوارزمية الطمس نفسها؛ لذا يعالج `detect_pii_regions_cv2(..., mode="calibrated")` تباين الإضاءة عبر `cv2.createCLAHE` قبل استخراج المناطق.
2. لاختبار كشف التلاعب في `C2PA`: انسخ مصفوفة البايتات عبر `tampered = bytearray(asset_bytes); tampered[-5] ^= 0xFF` ثم مرّر `bytes(tampered)` إلى `verify_c2pa_provenance_manifest`.

</details>

---

[العودة إلى صفحة المحطة 19](README.md)
