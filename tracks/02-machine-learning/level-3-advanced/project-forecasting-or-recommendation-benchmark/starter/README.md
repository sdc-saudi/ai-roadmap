# Starter Kit — Forecasting or recommendation benchmark

مشروع معياري مزدوج لتقييم نماذج التنبؤ الزمني (`Holt-Winters`) وأنظمة التوصية (`Matrix Factorization`) مقابل خطوط الأساس ببايثون القياسية.

## التشغيل السريع

```bash
python3 benchmark_ts_rec.py
```

## خطوات التطوير المقترحة
1. أضف نموذج `LagRidge` إلى مسار السلاسل الزمنية وقارنه بنموذج `Holt-Winters` في جدول موحد.
2. أضف مقياس `Catalog Coverage` وحلاً احتياطياً (`Fallback to Popularity`) لمستخدم جديد بدون تفاعلات (`Cold Start`).
3. اختبر حساسية التنبؤ لإضافة شذوذ يوم واحد في بيانات التدريب وتأكد من متانة النموذج.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
