# الواجب الخفيف — `Preprocessing & feature engineering` | المعالجة المسبقة وهندسة الخصائص

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المبتدئ (`Beginner`)  
> **الهدف:** تطبيق محوّل `RobustScaler` المعتمد على الوسيط والمدى الربيعي (`IQR`) ومقارنته عند وجود قيمة شاذة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/feature_pipeline_transformers.py`](examples/feature_pipeline_transformers.py) وتفحّص المخرجات.
2. **الخطوة 2:** أنشئ صنف `RobustScaler` يعتمد على `(x - median) / IQR` (مع حماية من `IQR == 0`).
3. **الخطوة 3:** اختبره على عمود `spend` بعد إضافة قيمة شاذة مثل `50000.0` ولاحظ ثبات التوسيع مقارنة بمحول `StandardScaler`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يحسب `RobustScaler` الوسيط والمدى الربيعي (`IQR`) من بيانات التدريب فقط.
- [ ] لا ينهار الكود عندما تكون `IQR == 0` في عمود ثابت.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/feature_pipeline_transformers.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لحساب الربع الأول والثالث في بايثون القياسية: رتّب القيم ثم خذ `sorted_vals[n // 4]` و`sorted_vals[(3 * n) // 4]`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
