# الواجب الخفيف — `LLMOps and inference observability` | عمليات النماذج اللغوية ومراقبة الاستدلال

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** بناء كاشف تراجع زمن الاستجابة (`p95 Regression Detector`) ومراقب ميزانية المستأجرين داخل محرك التتبع.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/llmops_telemetry_engine.py`](examples/llmops_telemetry_engine.py) وقارن مؤشرات `p-v1.0` مقابل `p-v2.0`.
2. **الخطوة 2:** أضف دالة `detect_version_regression(summary, baseline_ver, candidate_ver, max_p95_increase_pct=25.0)` تُعيد `"REGRESSION"` إذا زاد `total_p95_ms` عن النسبة المسموحة.
3. **الخطوة 3:** أضف دالة `check_tenant_budgets(cost_map, budget_limit_usd=0.001)` تعيد قائمة المستأجرين الذين تجاوزوا سقف الميزانية.
4. **الخطوة 4:** اختبر الدالتين على مقارنة `p-v1.0` مع `p-v2.0` وتأكد من التقاط التراجع في الكمون.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] كشف تراجع `p95` لنسخة `p-v2.0` تلقائياً (`1080ms` مقابل `480ms`).
- [ ] فرز وتحديد المستأجرين المتجاوزين لحد التكلفة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/llmops_telemetry_engine.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف تتبع معدل فشل القوالب المهيكلة (`schema_valid: bool`) لكل `prompt_version` داخل الملخص.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. نسبة الزيادة المئوية: `((cand_p95 - base_p95) / base_p95) * 100.0`.
2. استخدم `[tenant for tenant, spend in cost_map.items() if spend > budget_limit_usd]` لقائمة المتجاوزين.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
