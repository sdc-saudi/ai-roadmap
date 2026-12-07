# Starter Kit — Cohort or forecasting analysis

نواة عملية لمشروع المستوى المتقدم تجمع نمذجة `Star Schema` وعقود الجودة واحتفاظ المجموعات في SQL والتنبؤ بالسلاسل الزمنية.

## التشغيل السريع

```bash
python3 cohort_forecast_engine.py
```

## خطوات التطوير المقترحة
1. أضف تجزئة `RFM` في Python أو SQL وأظهر إجمالي القيمة الدائمة (`LTV`) لكل شريحة بجانب منحنى الاحتفاظ.
2. أضف توثيق مخطط `LineageDAG` يربط `fact_transactions` بمخرجات المجموعات والتنبؤ.
3. أضف مقارنة بين نموذجين للتنبؤ (`Seasonal/Last-Value Naive` مقابل `Double Exponential Smoothing`) في التقرير النهائي.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
