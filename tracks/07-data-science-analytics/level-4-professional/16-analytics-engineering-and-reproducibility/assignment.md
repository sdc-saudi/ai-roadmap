# الواجب الخفيف — `Analytics engineering and reproducibility` | هندسة التحليلات وقابلية التكرار

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة جدول مستهلك ثانٍ `mart_customer_summary` يظهر إجمالي الطلبات والإنفاق لكل عميل مع اختبار `not_null` و`unique`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/analytics_dbt_style_pipeline.py`](examples/analytics_dbt_style_pipeline.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف بناء جدول `mart_customer_summary` إلى `build_analytics_models(conn)` يجمع من `int_completed_orders_enriched` حسب `customer_id, city, segment`.
3. **الخطوة 3:** أضف اختباراً في `run_schema_and_business_tests(conn)` يتحقق من تفرد `customer_id` داخل `mart_customer_summary` وعدم تجاوز `net_sar` الصفر عكسياً.
4. **الخطوة 4:** تحقق عبر `assert` من تساوي مجموع `net_revenue_sar` في `mart_daily_revenue` و`mart_customer_summary` (`3000.0` ريال).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق إجمالي الإيراد بين جداول `Marts` المختلفة (`3000.0`).
- [ ] اجتياز جميع الاختبارات الآلية وبقاء بصمة `mart_sha256` ثابتة عند إعادة التشغيل.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/analytics_dbt_style_pipeline.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `DROP TABLE IF EXISTS mart_customer_summary; CREATE TABLE mart_customer_summary AS SELECT ...`.
2. تذكر أن العميل `C2` لديه طلب واحد مكتمل وآخر مسترجع، لذا يظهر بإجمالي `500.0` في `int_completed_orders_enriched`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
