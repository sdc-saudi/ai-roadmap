[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المحطات:** `16` – `19` (`4` محطات) · **مشروع التخرج:** [`project-scalable-model-serving-platform`](project-scalable-model-serving-platform/README.md)

ينقل هذا المستوى منظومة هندسة عمليات تعلّم الآلة (`MLOps`) إلى **منصة تقديم نماذج `ML` و`LLM` مؤسسية عالية الاعتمادية والكفاءة**: التوسع التلقائي (`HPA/KEDA`) وتخفيف الحمل الانتقائي (`Load Shedding`)، هندسة الاعتمادية ومعدل استهلاك ميزانية الأخطاء متعدد النوافذ وقواعد `PrometheusRule` وتمارين استعادة `SQLite DR`، تحسين التكلفة والأداء عبر تكميم `ONNX Runtime INT8` ونموذج `Roofline` واقتصاديات `FinOps`، الحوكمة وبوابات الإطلاق ككود وفق `PDPL` و`EU AI Act` و`ISO/IEC 42001` و`NIST AI RMF`، وأخيراً توحيد كافة الطبقات في مشروع التخرج متعدد الخدمات.

---

## محطات المستوى ومشروع التخرج

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16** | [التقديم القابل للتوسع والتوسع التلقائي — **Scalable serving and autoscaling**](16-scalable-serving-and-autoscaling/README.md) | Colab Notebook | [`autoscaling_capacity_sim.py`](16-scalable-serving-and-autoscaling/examples/autoscaling_capacity_sim.py) · [`k8s/hpa-keda-gpu.yaml`](16-scalable-serving-and-autoscaling/examples/k8s/hpa-keda-gpu.yaml) |
| **17** | [الاعتمادية والتعافي من الكوارث — **Reliability and disaster recovery**](17-reliability-and-disaster-recovery/README.md) | Colab Notebook | [`reliability_dr_simulator.py`](17-reliability-and-disaster-recovery/examples/reliability_dr_simulator.py) · [`k8s/prometheus-slo-rules.yaml`](17-reliability-and-disaster-recovery/examples/k8s/prometheus-slo-rules.yaml) |
| **18** | [تحسين التكلفة والأداء — **Cost and performance optimization**](18-cost-and-performance-optimization/README.md) | Colab Notebook | [`finops_inference_optimizer.py`](18-cost-and-performance-optimization/examples/finops_inference_optimizer.py) |
| **19** | [الحوكمة وبوابات الإطلاق الإنتاجي — **Governance and release gates**](19-governance-and-release-gates/README.md) | Case Study Worksheet | [`worksheet.md`](19-governance-and-release-gates/worksheet.md) · [`release_gate_auditor.py`](19-governance-and-release-gates/examples/release_gate_auditor.py) |
| **المشروع** | [**مشروع التخرج: منصة قابلة للتوسع لتقديم النماذج — Scalable model serving platform**](project-scalable-model-serving-platform/README.md) | Graduation Capstone | [`starter/compose.yaml`](project-scalable-model-serving-platform/starter/compose.yaml) · [`starter/serving_platform.py`](project-scalable-model-serving-platform/starter/serving_platform.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16](16-scalable-serving-and-autoscaling/README.md)
