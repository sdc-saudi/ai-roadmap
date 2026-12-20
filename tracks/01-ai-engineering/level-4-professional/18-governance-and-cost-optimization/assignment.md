# الواجب العملي — الحوكمة وتحسين التكلفة (`Governance & Cost Optimization`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** بناء نمذجة تكلفة كلية (`TCO`) واقعية تشمل التخزين المخبّأ للموجّه (`Prompt Caching`) وواجهة الدفعات (`Batch API 50%`) ورموز التفكير وبنية المتجهات، وربطها بقواطع ميزانية المستأجرين وورقة الحوكمة السعودية (`SDAIA / PDPL`) و`NIST AI RMF`.

---

## المطلوب تنفيذه (`Tasks`)

1. **الخطوة 1 — تشغيل حاسبة `TCO` على حجمين مختلفين (`50k` و`250k`):**
   نفّذ الأمرين التاليين وقارن كيف يتصرف كل من تكلفة `LLM` وتكلفة البنية التحتية (`Vector DB + Embeddings + Reranker`) عند مضاعفة الحمل `5` مرات:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 examples/finops_cost_model.py --requests 50000
   PYTHONDONTWRITEBYTECODE=1 python3 examples/finops_cost_model.py --requests 250000
   ```
2. **الخطوة 2 — استكمال ورقة الحوكمة غير المحلولة [`worksheet.md`](worksheet.md):**
   استبدل جميع الخانات الفارغة (`[ ... ]` و`<!-- اكتب قرارك هنا -->`) بأرقام حقيقية من مخرجات الخطوة 1، مع استيفاء جداول:
   - قواطع دائرة الميزانية (`80%` `SOFT_ALERT`، و`90%` `DEGRADE_TO_FAST_MODEL`، و`100%` `HARD_CAP_BLOCK`).
   - مصفوفة الامتثال لنظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`).
   - خريطة ضوابط `NIST AI RMF 1.0` (`Govern`، `Map`، `Measure`، `Manage`).
3. **الخطوة 3 — اختبار أثر `reasoning_effort` و`Batch API` برمجياً:**
   أنشئ `WorkloadProfile` جديداً في بايثون يقارن `reasoning_effort="high"` مقابل `reasoning_effort="low"` مع تفعيل `batch_api_share=0.50`، وتحقق من مقدار انخفاض بند `llm_reasoning_overhead_cost_usd` وبند `batch_api_savings_usd`.
4. **الخطوة 4 — التحقق الآلي عبر بوابة `pytest`:**
   شغّل حزمة اختبارات التحقق وتأكد من نجاح جميع الاختبارات (`100%`):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_finops_governance_checkpoint.py
   ```

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] تشغيل [`examples/finops_cost_model.py`](examples/finops_cost_model.py) بالوضعين النصي و`--json` دون أخطاء.
- [ ] التحقق من أن `calculate_monthly_tco()` يحسب فعلياً وفورات `Prompt Caching`، وخصم `Batch API (50%)`، ومضاعف `reasoning_effort`، وتكلفة `Vector DB + Embedding + Reranker`.
- [ ] التحقق من انتقال `evaluate_tenant_spend_cap()` عبر الحالات الأربع بدقة عند الحدود (`79.9%`، `80.0%`، `90.0%`، `100.0%`).
- [ ] استكمال جميع قرارات `SDAIA / PDPL` و`NIST AI RMF` في [`worksheet.md`](worksheet.md).
- [ ] اجتياز جميع اختبارات [`tests/test_finops_governance_checkpoint.py`](tests/test_finops_governance_checkpoint.py) بنسبة `100%`.

---

[العودة إلى صفحة المحطة 18](README.md)
