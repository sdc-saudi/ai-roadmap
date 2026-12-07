# الواجب الخفيف — `NumPy & Pandas` | التعامل مع البيانات الجدولية

> **المدة المقترحة:** 25 دقيقة · **المستوى:** حسب الحاجة (`As Needed`)  
> **الهدف:** تنظيف جدول طلبات غير نظيف واستخراج مؤشرات أداء المدن والفئات باستخدام `NumPy` و`Pandas`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح [`notebook.ipynb`](notebook.ipynb) على Google Colab (أو شغّل [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) محلياً بعد تثبيت `numpy` و`pandas`).
2. **الخطوة 2:** باستخدام نفس بيانات [`examples/sample_orders.csv`](examples/sample_orders.csv)، احسب:
   - إجمالي الإيرادات ومتوسط قيمة الطلب (`Average Order Value`) لكل فئة (`category`).
   - نسبة الطلبات التي كانت فيها الأسعار مفقودة قبل التنظيف.
3. **الخطوة 3:** أنشئ عموداً جديداً `high_value` بقيمة `True` إذا كان `revenue_sar >= 400` و`False` خلاف ذلك باستخدام `np.where()` أو مقارنة متجهة دون أي حلقة `for`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تم التخلص من الصف المكرر (`order_id == 1002`) والصف الشاذ (`qty == -1`)، ليبقى `11` صفاً نظيفاً.
- [ ] توحّد اسم مدينة الرياض (`riyadh` ← `Riyadh`).
- [ ] لا توجد أي قيم مفقودة (`NaN`) في عمود `unit_price_num` بعد التعويض بوسيط الفئة.
- [ ] تم حساب عمود `high_value` بطريقة متجهة (`Vectorized`).

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لتوحيد أسماء المدن: `df["city"].str.strip().str.title()`.
2. لتعويض القيمة المفقودة بوسيط نفس الفئة: `df.groupby("category")["unit_price_num"].transform("median")`.
3. لإنشاء عمود منطقي متجه: `clean["high_value"] = clean["revenue_sar"] >= 400`.

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
