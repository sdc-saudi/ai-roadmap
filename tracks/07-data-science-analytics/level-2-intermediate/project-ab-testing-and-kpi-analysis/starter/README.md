# Starter Kit — A/B testing and KPI analysis

نواة عملية لمشروع المستوى المتوسط بمكتبات Python القياسية لتقييم تجارب A/B وإصدار قرار الإطلاق التنفيذي.

## التشغيل السريع

```bash
python3 ab_kpi_analyzer.py
```

## خطوات التطوير المقترحة
1. أضف تقسيم الشرائح (`iOS / Android / Web`) مع تطبيق تصحيح `Holm-Bonferroni` لاكتشاف الفروقات بين المنصات.
2. أضف قارئ إعدادات `JSON` لتحديد `alpha` و`min_practical_uplift_pp` و`max_refund_rate` دون تعديل الكود.
3. أضف اختبارات حالة الفشل عند حدوث `SRM` أو كسر المؤشر الوقائي لمعدل الاسترجاع (`refund_rate`).

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
