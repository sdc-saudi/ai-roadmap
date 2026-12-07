[🏠 الرئيسية](../../../README.md) · [🗺️ فهرس المسار](../README.md) · [⬅️ المستوى المتوسط](../level-2-intermediate/README.md) · [المستوى التالي ➡️](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المحطات:** `11` – `15` · **المشروع الختامي:** [`project-monitoring-and-drift-alerts`](project-monitoring-and-drift-alerts/README.md)

ينقل هذا المستوى نظام التعلّم الآلي من مجرد نموذج منشور إلى **منظومة تشغيلية ذاتية المراقبة والتحديث**: جدولة خطوط إعادة التدريب عبر الرسوم البيانية الموجهة (`DAGs`)، رصد انحراف البيانات والتنبؤات إحصائياً (`PSI` و`KS`)، توحيد الخصائص بين التدريب والإنتاج عبر مخازن الخصائص (`Feature Stores`)، تأمين الأسرار وتنقيح السجلات، ومراقبة استدلال النماذج اللغوية (`LLMOps`) من حيث الزمن والتكلفة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **11** | [التنسيق وإعادة التدريب المجدول — **Orchestration and scheduled retraining**](11-orchestration-and-scheduled-retraining/README.md) | Colab Notebook | [`retraining_dag_orchestrator.py`](11-orchestration-and-scheduled-retraining/examples/retraining_dag_orchestrator.py) |
| **12** | [المراقبة وكشف انحراف البيانات والنماذج (Drift) — **Monitoring and drift detection**](12-monitoring-and-drift-detection/README.md) | Colab Notebook | [`drift_monitoring_engine.py`](12-monitoring-and-drift-detection/examples/drift_monitoring_engine.py) |
| **13** | [مدخل إلى مخازن الخصائص (Feature Stores) — **Feature stores overview**](13-feature-stores-overview/README.md) | Colab Notebook | [`sqlite_feature_store.py`](13-feature-stores-overview/examples/sqlite_feature_store.py) |
| **14** | [الأمن وإدارة الأسرار والمفاتيح — **Security and secrets management**](14-security-and-secrets-management/README.md) | Colab Notebook | [`secrets_and_redaction_guard.py`](14-security-and-secrets-management/examples/secrets_and_redaction_guard.py) |
| **15** | [عمليات النماذج اللغوية (LLMOps) ومراقبة الاستدلال — **LLMOps and inference observability**](15-llmops-and-inference-observability/README.md) | Colab Notebook | [`llmops_telemetry_engine.py`](15-llmops-and-inference-observability/examples/llmops_telemetry_engine.py) |
| **🏁** | [**مشروع المستوى: نظام مراقبة وتنبيهات انحراف النماذج — Monitoring and drift alerts**](project-monitoring-and-drift-alerts/README.md) | Capstone Project | [`starter/drift_alert_service.py`](project-monitoring-and-drift-alerts/starter/drift_alert_service.py) |

---

[🗺️ العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 11 ➡️](11-orchestration-and-scheduled-retraining/README.md)
