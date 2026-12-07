# الواجب الخفيف — `Anomaly detection` | كشف الشذوذ

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة كاشف `iqr_fence_flags` ومقارنة تأثير تغيير عتبة `Isolation Forest` من أعلى `4%` إلى أعلى `12%`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/anomaly_detectors.py`](examples/anomaly_detectors.py) ولاحظ إخفاق `MAD` مع الشذوذ السياقي.
2. **الخطوة 2:** أضف دالة `iqr_fence_flags(values, k=1.5)` تحدد القيم خارج `[Q1 - k*IQR, Q3 + k*IQR]`.
3. **الخطوة 3:** اختبر قطع أعلى `10` مقابل `18` مقابل `30` نقطة في `IsolationForestDetector` واطبع ثلاثية `(Precision, Recall, F1)` لكل قطع.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] إظهار المقايضة الواضحة بين ارتفاع `Precision` عند القطع الضيق وارتفاع `Recall` عند القطع الأوسع.
- [ ] نجاح تشغيل السكربت الكامل دون أخطاء.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/anomaly_detectors.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `cutoff = sorted(scores, reverse=True)[top_k - 1]` لمسح قيم `top_k in [10, 18, 30]`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
