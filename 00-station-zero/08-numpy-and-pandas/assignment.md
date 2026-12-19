# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التعامل مع البيانات عبر `NumPy` و`Pandas`

> **المدة المقترحة:** 30 دقيقة · **المجموعة:** حسب الحاجة (`As Needed`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنظيف ملف [`examples/sample_orders.csv`](examples/sample_orders.csv) الحقيقي دون تعديل بيانات الإدخال الأصلية، وحماية حساب التشابه الجيبي ضد المتجهات الصفرية، وبناء تقرير الفئات والطلبات عالية القيمة متجهياً دون أي حلقة `for`، واجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_numpy_pandas_checkpoint.py`](tests/test_numpy_pandas_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تنظيف `sample_orders.csv` الحقيقي** | `11` صفاً نظيفاً من `13` | إزالة الصف المكرر (`1002`) والكمية السالبة (`1005`) وتوحيد `Riyadh` إلى `4` طلبات |
| **تعويض الأسعار المفقودة دون `NaN`** | `0` قيم مفقودة متبقية | تعويض سعر `1003` (`Electronics`) بقيمة `455.0` وسعر `1010` (`Accessories`) بقيمة `37.5` عبر وسيط الفئة |
| **عدم المساس بالجدول الأصلي (`Immutability`)** | تطابق تام مع النسخة الأصلية | عدم تعديل `raw_df` الممرَّر إلى `clean_orders()` وتفادي أعطال `SettingWithCopy` |
| **صمود خط التنظيف أمام بيانات فاسدة** | تمرير صفوف عدائية بلا انهيار | رفض الكميات `0` و`-3` والنصوص غير الرقمية، ومعالجة الأسعار السالبة والعملات المزوّدة بفواصل آلاف، واللجوء للوسيط العام عند خلو فئة كاملة من الأسعار |
| **حماية التشابه الجيبي في `NumPy`** | `ValueError` للمتجه الصفري | مصفوفة متناظرة بقطر `1.0` ورفض صريح لأي متجه صفري بدلاً من إنتاج `NaN` صامت |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة خط التنظيف ومعالجة الحالات الحدية (8 دقائق)
افحص [`examples/clean_orders_pipeline.py`](examples/clean_orders_pipeline.py) و[`examples/sample_orders.csv`](examples/sample_orders.csv) وتحقق من:
1. كيف تفصل دالة `parse_sar_prices()` نص `"SAR"` وفواصل الآلاف وتحوّل الأسعار غير الموجبة (`<= 0`) إلى `NaN` قبل مرحلة التعويض.
2. كيف يستخدم خط التنظيف `groupby("category")["unit_price_num"].transform("median")` مع احتياطي الوسيط العام إذا كانت جميع أسعار فئة ما مفقودة.
3. كيف تضمن `cosine_similarity_matrix()` عدم تمرير متجه صفري يتسبب في قسمة على صفر (`NaN`).

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) للتقرير المتجه للطلبات عالية القيمة (14 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `build_category_and_high_value_report(clean_df: pd.DataFrame, threshold: float = 400.0)`:
1. اعمل على نسخة `df = clean_df.copy()` دون تعديل الجدول الممرَّر.
2. أنشئ عموداً منطقياً متجهاً `high_value` بقيمة `True` عندما يكون `revenue_sar >= threshold` باستخدام `np.where` أو مقارنة متجهة مباشرة (ممنوع استخدام `for` أو `.iterrows()`).
3. احسب لكل فئة (`category`) عبر `groupby("category", as_index=False).agg(...)`: عدد الطلبات (`orders`)، وإجمالي الإيرادات (`total_revenue_sar`)، ومتوسط قيمة الطلب (`avg_order_value_sar`)، وعدد الطلبات عالية القيمة (`high_value_orders`)، ونسبتها المئوية (`high_value_share_pct`).
4. تأكد من اختفاء رسالة `[Learner TODO Pending]` وتحقق أن عدد الطلبات عالية القيمة في `sample_orders.csv` يساوي `5` طلبات.

### المهمة 3 — تشغيل السكربت وبوابة `pytest` الآلية (8 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/clean_orders_pipeline.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_numpy_pandas_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `09`

- [ ] التحقق من قراءة ملف [`examples/sample_orders.csv`](examples/sample_orders.csv) الفعلي في [`notebook.ipynb`](notebook.ipynb) بدلاً من بيانات مصغّرة مكتوبة يدوياً.
- [ ] التحقق من عدم استخدام `.iterrows()` والاعتماد على `.copy()` و`.loc` والعمليات المتجهة في كل الحسابات.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من نتائج `high_value` ومؤشرات الفئات.
- [ ] اجتياز جميع اختبارات [`tests/test_numpy_pandas_checkpoint.py`](tests/test_numpy_pandas_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
