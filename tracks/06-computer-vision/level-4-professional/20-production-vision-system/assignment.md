# الواجب التطبيقي — `Production vision system` | نظام رؤية حاسوبية جاهز للإنتاج

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Level 4: Professional`)  
> **الهدف:** بناء بوابة اعتماد إطلاق تدريجي (`Canary Rollout Gate`) تفحص استجابات خدمة `FastAPI` ومقاييس `Prometheus` لتمنع ترقية الإصدار عند ارتفاع انجراف الإضاءة `PSI` أو تغبّش العدسة أو توقف طمس `PDPL`.

---

## المطلوب تنفيذه (`Tasks`)

1. **الخطوة 1 — تشغيل الخدمة وفحص التكافؤ والاستدعاء:** شغّل [`examples/production_vision_system.py`](examples/production_vision_system.py) وتحقّق من تكافؤ `ONNX Runtime` (`max_diff < 1e-4`) وتفوّق استدعاء `SAHI` على التصغير الكامل للمشهد.
2. **الخطوة 2 — استكمال تحدي `# TODO` في الدفتر التفاعلي:** افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة `evaluate_production_canary_gate(frame_reports, max_drift_ratio=0.20, min_pdpl_per_nominal=2)` لتحسب نسبة الإطارات المصابة بالانجراف وتتحقق من استمرار طمس المناطق الحساسة في كل إطار سليم.
3. **الخطوة 3 — اختبار رفض الدفعة المتدهورة:** مرّر دفعة الإطارات الثمانية الكاملة (التي تضم إطار تغبّش وإطاري تحوّل ليلي بنسبة انجراف `3/8 = 37.5%`) وتحقّق من إرجاع القرار `"ROLLBACK_CANARY"`؛ ثم مرّر الإطارات الخمسة الاسمية فقط وتحقّق من إرجاع `"PROMOTE_CANARY"`.
4. **الخطوة 4 — التحقق من نظافة القياسات:** افحص مخرج `/metrics` وتأكد من خلوه تماماً من أي بايتات صور خام أو بيانات شخصية مع تسجيل عدادات `vision_pdpl_redactions_total` و`vision_visual_drift_alerts_total`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] تحقيق تكافؤ عددي `< 1e-4` بين نموذج `GroupNorm PyTorch` وجلسة `ONNX Runtime`.
- [ ] رصد حالة التغبّش البؤري (`Laplacian Variance < 35`) وانجراف الإضاءة (`PSI >= 0.25`) بدقة عبر واجهة `/v1/inspect`.
- [ ] نجاح التشغيل المحلي واختبارات `pytest` دون أخطاء أو تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/production_vision_system.py --out /tmp/sdc_t06_s20.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_production_vision_system_checkpoint.py
```

---

<details>
<summary>تلميحات هندسية مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لحساب نسبة الانجراف في `evaluate_production_canary_gate`: اقسم عدد العناصر التي تحقق `r["drift_alert"] is True` على `max(1, len(frame_reports))`.
2. للتحقق من سلامة طمس الخصوصية: افحص أن كل عنصر غير مصاب بانجراف الإضاءة الحاد يحقق `r["pdpl_redacted_regions"] >= min_pdpl_per_nominal`.

</details>

---

[العودة إلى صفحة المحطة 20](README.md)
