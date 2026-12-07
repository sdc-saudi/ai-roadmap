# الواجب الخفيف — `SQL analytics` | التحليل باستخدام SQL

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** كتابة استعلام SQL يحسب إيراد كل فئة منتجات (`category`) ومتوسط قيمة الطلب (`AOV`) للطلبات المكتملة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/sqlite_business_queries.py`](examples/sqlite_business_queries.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `query_category_summary(conn)` تعيد لكل `category`: إجمالي الوحدات (`units_sold`) وصافي الإيراد (`net_revenue_sar`).
3. **الخطوة 3:** استبعد الطلبات ذات الحالة `refunded` وتحقق من أن مجموع إيراد الفئات يساوي `4000.0` ريال تماماً.
4. **الخطوة 4:** أضف دالة `query_customer_aov(conn)` تعيد `ROUND(AVG(order_net_sar), 2)` لكل شريحة (`segment`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق مجموع إيراد الفئات مع إجمالي إيراد المدن (`4000.0`).
- [ ] استخدام الاستعلام المعلمي `?` عند التصفية حسب الفئة أو الشريحة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/sqlite_business_queries.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. اربط `order_items` بجدولي `orders` و`products` ثم صفّ `WHERE o.status = 'completed'`.
2. لحساب `AOV` على مستوى الطلب: جمّع كل طلب في CTE أولاً ثم احسب `AVG(order_net_sar)` لكل `segment`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
