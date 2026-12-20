[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** الوكلاء الأذكياء (`Agentic AI`) · **المحطات:** `16` – `20` · **المشروع الختامي:** [`project-governed-production-agent-audit-logs`](project-governed-production-agent-audit-logs/README.md)

يرفع هذا المستوى الوكلاء الأذكياء إلى **الاعتمادية والحوكمة الإنتاجية الكاملة**: قاطع الدائرة وإعادة المحاولة بالتأخير العشوائي الكامل (`Circuit Breaker & Full Jitter`) مع عزل التزامن (`Bulkhead`) ومفاتيح عدم التكرار `SHA-256`، صلاحيات `RBAC` ومقاومة `SSRF` وعزل التنفيذ على مستوى نظام التشغيل والحاويات والأنوية المصغّرة (`OS / Container / MicroVM Sandboxing`)، المراقبة القياسية عبر `OpenTelemetry` ومفتاح الإيقاف الطارئ المستديم فوق `SQLite` (`Observability & Persistent Kill-Switch`)، حوكمة وسجلات التدقيق الموقّعة بخوارزمية `HMAC-SHA256` وتدوير المفاتيح وفق `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`، وختاماً بناء منتج وكيل متكامل من البداية للنهاية.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16** | [التنسيق الإنتاجي الموثوق — **Reliable production orchestration**](16-reliable-production-orchestration/README.md) | Colab Notebook | [`reliable_orchestrator.py`](16-reliable-production-orchestration/examples/reliable_orchestrator.py) |
| **17** | [الصلاحيات والعزل الأمني (Sandboxing) — **Permissions and sandboxing**](17-permissions-and-sandboxing/README.md) | Colab Notebook | [`rbac_sandbox_guard.py`](17-permissions-and-sandboxing/examples/rbac_sandbox_guard.py) |
| **18** | [المراقبة والتعامل مع الحوادث — **Observability and incident handling**](18-observability-and-incident-handling/README.md) | Colab Notebook | [`observability_killswitch.py`](18-observability-and-incident-handling/examples/observability_killswitch.py) |
| **19** | [الحوكمة وسجلات التدقيق (Audit Trails) — **Governance and audit trails**](19-governance-and-audit-trails/README.md) | Case Study Worksheet | [`worksheet.md`](19-governance-and-audit-trails/worksheet.md) · [`audit_trail_governor.py`](19-governance-and-audit-trails/examples/audit_trail_governor.py) |
| **20** | [منتج وكيل ذكي متكامل — **End-to-end agent product**](20-end-to-end-agent-product/README.md) | Colab Notebook | [`end_to_end_agent_product.py`](20-end-to-end-agent-product/examples/end_to_end_agent_product.py) |
| **المشروع** | [**مشروع المستوى: وكيل إنتاجي محكوم مع سجلات تدقيق — Governed production agent with audit logs**](project-governed-production-agent-audit-logs/README.md) | Capstone Project | [`starter/governed_agent_service.py`](project-governed-production-agent-audit-logs/starter/governed_agent_service.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16](16-reliable-production-orchestration/README.md)
