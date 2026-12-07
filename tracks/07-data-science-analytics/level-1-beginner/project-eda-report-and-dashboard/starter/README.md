# Starter Kit — EDA report and dashboard

نواة عملية لمشروع المستوى المبتدئ تعمل بمكتبات Python 3.12 القياسية و`sqlite3` المدمج لتنظيف الطلبات وإصدار تقرير الـ EDA ولوحة المؤشرات.

## التشغيل السريع

```bash
python3 eda_dashboard.py
```

## خطوات التطوير المقترحة
1. وسّع `seed_and_clean_warehouse()` لقراءة ملف CSV خارجي عبر `csv.DictReader`.
2. أضف حساب `IQR` ووسم القيم الشاذة وعرض تقرير مقارن للإيراد معها وبدونها.
3. أضف وحدة اختبارات `tests/test_eda_dashboard.py` تغطي 5 حالات حدية للبيانات.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
