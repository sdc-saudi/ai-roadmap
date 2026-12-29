# واجب إثبات البناء — المحطة 17: الاعتمادية والتعافي من الكوارث (`Reliability & Disaster Recovery`)

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** بناء مدقق جاهزية اعتمادية شامل يربط معدل استهلاك ميزانية الأخطاء متعدد النوافذ (`Burn Rate`) بتدقيق قالب `PrometheusRule`، والتحويل متعدد المناطق عبر `VirtualClock`، وتمرين استعادة سجل `SQLite` بالتحقق من `SHA-256`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) ولاحظ كيف يُخمد النظام التنبيه المتخلف عند عودة نافذتي `5m` و`30m` إلى الصفر رغم ارتفاع `1h` و`6h`.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`12` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_reliability_dr_checkpoint.py
   ```

### المهمة 2 — اختبار منطقة ثالثة بعيدة (`DR SLA Breach`) وتلاعب بصمة `SHA-256`
1. أضف منطقة ثالثة `us-east-1` (`replication_lag_s=15.0` و`failover_switch_s=45.0`) إلى `MultiRegionFailoverRouter` وافتح قاطعي الدائرة للمنطقتين الأوليين؛ تحقق من اختيار `us-east-1` مع تسجيل `dr_sla_met=False` بسبب تجاوز `RTO/RPO`.
2. استدعِ `run_sqlite_registry_dr_drill(tmp_dir, simulate_artifact_tamper=True)` وتأكد من كشف التلاعب في ملف الأوزان `fraud_v1_1.bin` وإرجاع `sha256_verified=False`.

### المهمة 3 — إكمال تحدي بوابة جاهزية الاعتمادية في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `evaluate_dr_readiness_gate(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تقيّم حالة معدل استهلاك ميزانية الأخطاء عبر `evaluate_error_budget_burn()`.
2. تدقق قالب `PrometheusRule` عبر `audit_prometheus_rule_manifest()`.
3. تنفّذ تمرين `run_sqlite_registry_dr_drill()` داخل مجلد مؤقت معزول.
4. ترجع `{"ready_for_prod": bool, "burn_severity": str, "release_freeze": bool, "prom_rule_passed": bool, "sqlite_rpo_zero": bool, "blockers": list[str]}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] إثبات إطلاق `PAGE_SEV1` عند `1h >= 14.4` و`5m >= 14.4`، وإخماد التنبيه تلقائياً عند تعافي النافذة القصيرة.
- [ ] اجتياز تدقيق [`examples/k8s/prometheus-slo-rules.yaml`](examples/k8s/prometheus-slo-rules.yaml) عبر `PyYAML` و`Pydantic` ورفض التنبيهات أحادية النافذة.
- [ ] إثبات انتقال قاطع الدائرة `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` عبر `VirtualClock` دون أي `time.sleep`.
- [ ] إثبات نجاح `sqlite3.Connection.backup()` والاستعادة بقيمة `RPO = 0` ومطابقة `SHA-256` بعد تلف القاعدة الرئيسية.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_reliability_dr_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف قاعدة ثالثة داخل `PrometheusRule` لمعدل الاستهلاك البطيء جداً (`3d >= 1.0` و`6h >= 1.0`) وحدث `audit_prometheus_rule_manifest()` للتحقق من وجودها اختيارياً.

---

[العودة إلى صفحة المحطة 17](README.md)
