# Starter Kit — Executive analytics dashboard with lineage

نواة منصة التحليلات التنفيذية لمشروع المستوى المحترف: طبقات `SQLite` الحتمية + عقود الجودة + تتبع المصدر على مستوى الأعمدة + لوحة `SCQA`.

## التشغيل السريع

```bash
python3 executive_dashboard_lineage.py
```

## خطوات التطوير المقترحة
1. أضف مؤشراً ثانياً معتمداً (`Gold`) مثل `Logo Retention Rate` إلى `certified_metrics` مع ربطه في `lineage_edges`.
2. أضف دالة `blast_radius(raw_col)` تكمّل `trace_upstream()` لعرض اللوحات المتأثرة عند تغيير أي عمود مصدر.
3. أضف ملف اختبارات متكامل يتحقق من فشل `run_contracts_gate()` عند حقن عميل يتيم أو قيمة سالبة.

---

[⬅️ العودة إلى صفحة المشروع](../README.md)
