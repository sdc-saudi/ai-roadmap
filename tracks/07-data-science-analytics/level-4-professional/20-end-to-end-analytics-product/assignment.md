# الواجب الخفيف — `End-to-end analytics product` | منتج تحليلي متكامل

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** توسيع `build_end_to_end_product()` لإضافة مؤشر `repeat_customer_rate_pct` والتحقق من عدم قبول أي مبلغ صافي سالب.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/end_to_end_analytics_product.py`](examples/end_to_end_analytics_product.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف استعلاماً يحسب نسبة العملاء الذين اشتروا أكثر من مرة (`HAVING COUNT(*) >= 2`) في `stg_clean_orders`.
3. **الخطوة 3:** أضف فحصاً في مرحلة `Contract Gate` يرفض التشغيل إذا كان هناك أي صف في `stg_clean_orders` بقيمة `net_sar < 0`.
4. **الخطوة 4:** أضف حقل `stg_clean_orders.customer_id` إلى قاموس `lineage` ووثّق مصدره من `raw_events.customer_id`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ظهور نسبة التكرار بدقة (`75.0%` للبيانات الحالية: `60` عميلاً متكرراً من أصل `80` عميلاً غير ملوثين بين المجموعتين).
- [ ] إطلاق `RuntimeError` عند وجود صف صافي سالب (مثلاً `refund_sar > gross_sar`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/end_to_end_analytics_product.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. من أصل `80` عميلاً (`C001..C080`)، لدى `60` عميلاً (`cid_num % 4 != 0`) طلبان لكل منهم -> `60 / 80 = 75.0%`.
2. أضف `SELECT COUNT(*) FROM stg_clean_orders WHERE net_sar < 0` إلى مرحلة العقد.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
