# الواجب العملي — التقييم الإنتاجي والاستجابة للحوادث (`Production Evaluation & Incident Response`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** تحليل آثار تتبع `OpenTelemetry GenAI` الإنتاجية، وحساب مئينيات `TTFT/E2E p95` ومعدلات الامتناع وفشل الاستشهاد والأمان، وإطلاق التراجع التلقائي (`Rollback`) وتصدير حالات تراجع منقّحة تماماً من `PII` والأسرار.

---

## المطلوب تنفيذه (`Tasks`)

1. **الخطوة 1 — تشغيل مراقب الحوادث على آثار `OpenTelemetry GenAI`:**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 examples/incident_monitor_and_runbook.py
   ```
   راقب الفرق بين النافذة السليمة (`prompt_v2.3` -> `OK`) والنافذة المتدهورة (`prompt_v2.4-canary` -> `SEV1` + تراجع تلقائي `should_rollback=True`).
2. **الخطوة 2 — استكشاف دفتر Colab وإكمال تمرين `# TODO`:**
   افتح [`notebook.ipynb`](notebook.ipynb) ونفّذ خلايا إصدار نطاقات `opentelemetry-sdk` الحية وتحليل التراجع، ثم أكمل دالة التمرين `classify_custom_window_and_export(...)` التي تجمع تنبيهات نافذة مخصّصة وتُرجع قائمة الحالات المنقّحة.
3. **الخطوة 3 — اختبار حجب الأسرار وبيانات `PDPL` عند التصدير:**
   تأكد أن تصدير حالات التراجع عبر `export_sanitized_regression_cases()` يزيل جميع المفاتيح ذات الشرطات (`sk-...`، `sk-proj-...`، `sk-ant-...`، `ghp_...`، `hf_...`، `Bearer ...`) والبيانات السعودية (`+9665...`، `05...`، `SA...`، الهوية الوطنية، والبريد الإلكتروني) دون بقاء أي تسريب.
4. **الخطوة 4 — اجتياز بوابة اختبارات إثبات البناء (`pytest`):**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_incident_response_checkpoint.py
   ```

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] النافذة السليمة (`healthy_baseline`) تعيد `overall_severity == "OK"` و`alerts == []` و`should_rollback == False`.
- [ ] النافذة المتدهورة (`incident_canary_v2_4`) تطلق تنبيهات `SEV1` و`SEV2` وتفعّل التراجع إلى `prompt_v2.3 / gpt-4.1-mini`.
- [ ] كل حالة مصدرة إلى `.jsonl` تخلو بنسبة `100%` من الأسرار وبيانات `PDPL`.
- [ ] نجاح جميع اختبارات [`tests/test_incident_response_checkpoint.py`](tests/test_incident_response_checkpoint.py) دون أخطاء.

---

[العودة إلى صفحة المحطة 19](README.md)
