# واجب إثبات البناء — المحطة 16: التقديم القابل للتوسع والتوسع التلقائي (`Scalable Serving & Autoscaling`)

> **المدة المقترحة:** 35–40 دقيقة · **المستوى:** المحترف (`Professional`)
> **الهدف:** بناء مدقق سعة شامل لخدمة استدلال `GPU` يجمع محاكاة التوسع التلقائي مع تأخير التشغيل البارد (`15–60s`)، وحماية سقف `max_replicas` عبر تخفيف الحمل الانتقائي (`503 + Retry-After`)، وتدقيق قوالب `Kubernetes HPA/KEDA`.

---

## المهام المطلوبة (`Proof-of-Build Tasks`)

### المهمة 1 — تشغيل المختبر وبوابة الاختبارات المرجعية
1. شغّل [`examples/autoscaling_capacity_sim.py`](examples/autoscaling_capacity_sim.py) وقارن نسبة الالتزام باتفاقية الخدمة (`SLO = 180ms` عبر `16` خطوة) بين سياسة `cpu_percent` وسياسة `concurrency_kv_queue`.
2. شغّل حزمة الاختبارات المرجعية وتأكد من نجاح جميع الاختبارات (`12` اختباراً):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_autoscaling_checkpoint.py
   ```

### المهمة 2 — اختبار أثر سقف `max_replicas` وتأخير التشغيل البارد (`Cold Start`)
1. قارن سلوك `GPUAutoscalingController(policy="concurrency_kv_queue")` على موجة ذروة `310 RPS` عند ضبط `max_replicas = 6` مقابل `max_replicas = 12` مع `cold_start_seconds = 30.0`.
2. راقب كيف يفرض `max_replicas = 6` سقفاً على السعة الجاهزة مما يجعل **تخفيف الحمل الانتقائي (`503 + Retry-After`)** عبر `create_load_shedding_app()` خط الدفاع الأخير لمنع انهيار الكمون.

### المهمة 3 — إكمال تحدي مخطط سعة التوسع التلقائي في [`notebook.ipynb`](notebook.ipynb)
أكمل الدالة `evaluate_autoscaling_readiness(...)` في خلية `# TODO` داخل [`notebook.ipynb`](notebook.ipynb) بحيث:
1. تشغّل `GPUAutoscalingController` بسياسة `concurrency_kv_queue` مع قيم `min_replicas` و`max_replicas` و`cold_start_seconds` و`slo_p95_ms` الممررة.
2. تدقق نص قوالب `Kubernetes HPA + KEDA` عبر `audit_autoscaling_manifests()`.
3. تحسب أقصى طلبات مقبولة متزامنة قبل تفعيل `503` وفق `(max_replicas * per_replica_concurrency) + max_queue_depth`.
4. ترجع `{"ready_for_prod": bool, "slo_compliance_pct": float, "peak_ready_replicas": int, "manifest_passed": bool, "max_admitted_requests": int, "blockers": list[str]}`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] إثبات تفوق `concurrency_kv_queue` على `cpu_percent` في نسبة التزام `SLO` وفي `p95_latency_ms` رغم وجود تأخير تشغيل بارد `30s`.
- [ ] التحقق من أن النسخ المطلوبة تدخل حالة `pending_cold_start_replicas` ولا تخدم الطلبات إلا بعد انقضاء `cold_start_seconds`.
- [ ] التحقق من إعادة `HTTP 503` مع ترويسة `Retry-After` للطلبات الفائضة مع بقاء `/healthz` عند `200 OK`.
- [ ] اجتياز تدقيق [`examples/k8s/hpa-keda-gpu.yaml`](examples/k8s/hpa-keda-gpu.yaml) عبر `PyYAML` ورفض `:latest` و`CPU-only HPA` و`minReplicaCount < 1`.
- [ ] اجتياز `PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_autoscaling_checkpoint.py` بنسبة `100%`.

---

## تحدٍ إضافي اختياري (`Stretch Goal` — 10 دقائق)

- أضف في `audit_autoscaling_manifests()` قاعدة تتحقق أيضاً من وجود `PodDisruptionBudget` (`policy/v1`) مع `minAvailable >= 1` لحماية النسخ الجاهزة أثناء صيانة عقد `GPU`، وأضف اختباراً حتمياً لذلك.

---

[العودة إلى صفحة المحطة 16](README.md)
