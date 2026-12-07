# Starter Kit — Benchmark 3 models with tuning

منصة مقارنة معيارية (`Benchmark Suite`) لتقييم 3 عائلات نماذج (`Logistic`، و`RandomForest`، و`GradientBoosting`) على طيّات تحقق متطابقة ببايثون القياسية.

## التشغيل السريع

```bash
python3 benchmark_suite.py
```

## خطوات التطوير المقترحة
1. أضف حلقة ضبط معاملات داخلية (`Grid/Random Tuning`) لكل من الغابة العشوائية والتعزيز التدرجي.
2. طبّق `Platt Calibration` على توقعات `OOF` للنموذج الفائز وقس انخفاض `Brier Score`.
3. أضف تقرير أهمية التبديل (`Permutation Importance`) لترتيب الخصائص الأربع الأكثر تأثيراً.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
