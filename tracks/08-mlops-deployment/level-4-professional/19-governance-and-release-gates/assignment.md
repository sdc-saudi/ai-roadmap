# واجب إثبات البناء — المحطة 19: الحوكمة وبوابات الإطلاق الإنتاجي (`Governance & Release Gates`)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** استكمال دراسة الحالة الفارغة في [`worksheet.md`](worksheet.md) وتجربة سلوك أداة `Policy-as-Code` عبر رموز الخروج `0` و`1` و`2` والتحقق من اكتمال **بطاقة النموذج** وصلاحية إعفاءات `VEX`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل أداة `Policy-as-Code` وتعبئة ورقة العمل
1. شغّل [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) على الحزم الثلاث في `examples/artifacts/` وسجّل جميع النتائج وبصمات التدقيق في [`worksheet.md`](worksheet.md).
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`8` اختبارات):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_release_gate_checkpoint.py
   ```

### المهمة 2 — اختبار انتهاء صلاحية إعفاء `VEX` وتغيير التاريخ المرجعي (`--as-of`)
1. شغّل الأداة على `examples/artifacts/rc_cab_review_v4_3.json` بتاريخ `--as-of 2026-10-15` وتأكد من رمز الخروج `2` (`MANUAL_CAB_REQUIRED`).
2. انسخ الحزمة إلى مسار مؤقت وغيّر تاريخ `expires_on` إلى تاريخ سابق (`2026-08-01`) مع شدة `CRITICAL` ثم أعد تشغيل الأداة وتأكد من تحوّل القرار فوراً إلى `BLOCK` برمز خروج `1`.

### المهمة 3 — توسيع سياسة بطاقة النموذج (`Model Card`)
1. افحص مخطط `ModelCardArtifact` في [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) وأضف حقلاً اختيارياً جديداً يوثّق رابط تقرير تقييم الأثر لحماية البيانات (`dpia_reference_url`) للأنظمة عالية المخاطر، واختبر رفض أي إصدار عالي المخاطر يفتقده.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] استكمال جميع الجداول وخانات الاختيار وسجل قرار `CAB` في [`worksheet.md`](worksheet.md).
- [ ] التحقق من رموز الخروج الثلاثة الحتمية (`0` للاعتماد، `1` للحظر، `2` للتصعيد إلى `CAB`).
- [ ] التحقق من كشف انتهاء إعفاء `VEX` وحظر `pickle` والمنطقة غير المطابقة لإقامة بيانات `PDPL`.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_release_gate_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف خيار `--audit-log <path.jsonl>` إلى `release_gate_auditor.py` لإلحاق كل قرار موقّع بصيغة سطر `JSON` واحد في سجل تدقيق غير قابل للتعديل (`Append-Only Audit Log`).

---

[العودة إلى صفحة المحطة 19](README.md)
