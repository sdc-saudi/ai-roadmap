# الواجب الخفيف — `SQL & databases` | قواعد البيانات ولغة SQL

> **المدة المقترحة:** 25 دقيقة · **المستوى:** حسب الحاجة (`As Needed`)  
> **الهدف:** كتابة 3 استعلامات SQL تحليلية عملية على قاعدة بيانات `SQLite` بدون تسرّب `JOIN` أو `SQL Injection`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/sdc_analytics_sql.py`](examples/sdc_analytics_sql.py) أو افتح [`notebook.ipynb`](notebook.ipynb) على Colab.
2. **الخطوة 2:** اكتب ونفّذ الاستعلامات الثلاثة التالية على نفس الجداول (`users`، `courses`، `enrollments`):
   - **الاستعلام 1:** حساب معدل الإكمال (`completion_rate_pct`) لكل متعلم عبر `SUM(completed) * 100.0 / COUNT(*)`.
   - **الاستعلام 2:** إيجاد جميع الدورات (`courses`) التي لا يوجد عليها أي تسجيل مكتمل (`completed = 1`) باستخدام `LEFT JOIN`.
   - **الاستعلام 3:** استخراج أعلى دورتين تقييماً في كل مسار باستخدام `ROW_NUMBER() OVER (PARTITION BY track ORDER BY avg_score DESC)` وإرجاع الصفوف حيث `rn <= 2`.
3. **الخطوة 3:** استعلم عن مدينة يمررها المستخدم كمتغير باستخدام المعاملات (`WHERE city = ?`) وليس `f-string`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استعلام الإكمال يعطي أرقاماً منطقية بين `0%` و`100%` (استخدم `100.0` لتجنب القسمة الصحيحة في SQLite!).
- [ ] استعلام الدورات غير المكتملة يستخدم `LEFT JOIN` ولا يحذف الدورات الصفرية.
- [ ] كل استعلام من Python يستخدم معاملات `(param,)` ولا يدمج النصوص مباشرة.
- [ ] عمل المثال التطبيقي بنجاح:
  ```bash
  python3 examples/sdc_analytics_sql.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. في SQLite: `5 / 10` تعطي `0` (قسمة أعداد صحيحة)! اضرب في `100.0` أو استخدم `CAST(... AS REAL)`.
2. لإيجاد الدورات التي لم يكملها أحد: ضع `AND e.completed = 1` داخل شرط الدمج `LEFT JOIN` نفسه (`ON c.course_id = e.course_id AND e.completed = 1`) ثم افحص `WHERE e.enrollment_id IS NULL`.

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
