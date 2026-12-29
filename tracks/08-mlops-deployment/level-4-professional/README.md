[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المحطات:** `16` – `20` · **المشروع الختامي:** [`project-scalable-model-serving-platform`](project-scalable-model-serving-platform/README.md)

ينقل هذا المستوى منظومة هندسة عمليات تعلّم الآلة (`MLOps`) إلى **منصة تقديم نماذج مؤسسية عالية الاعتمادية والكفاءة**: التوسع التلقائي (`Autoscaling`) والتجميع الدفعي الديناميكي (`Dynamic Micro-Batching`)، هندسة الاعتمادية والتعافي من الكوارث (`Multi-Region Failover` و`Error Budgets` و`Canary Rollback`)، تحسين تكلفة الاستدلال (`FinOps & Quantization`)، الحوكمة وبوابات الإطلاق عبر دراسة حالة تنفيذية، وأخيراً توحيد كافة المكونات في منصة تعلّم آلي إنتاجية متكاملة.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16** | [التقديم القابل للتوسع والتوسع التلقائي — **Scalable serving and autoscaling**](16-scalable-serving-and-autoscaling/README.md) | Colab Notebook | [`autoscaling_capacity_sim.py`](16-scalable-serving-and-autoscaling/examples/autoscaling_capacity_sim.py) · [`k8s/hpa-keda-gpu.yaml`](16-scalable-serving-and-autoscaling/examples/k8s/hpa-keda-gpu.yaml) |
| **17** | [الاعتمادية والتعافي من الكوارث — **Reliability and disaster recovery**](17-reliability-and-disaster-recovery/README.md) | Colab Notebook | [`reliability_dr_simulator.py`](17-reliability-and-disaster-recovery/examples/reliability_dr_simulator.py) |
| **18** | [تحسين التكلفة والأداء — **Cost and performance optimization**](18-cost-and-performance-optimization/README.md) | Colab Notebook | [`finops_inference_optimizer.py`](18-cost-and-performance-optimization/examples/finops_inference_optimizer.py) |
| **19** | [الحوكمة وبوابات الإطلاق الإنتاجي — **Governance and release gates**](19-governance-and-release-gates/README.md) | Case Study Worksheet | [`worksheet.md`](19-governance-and-release-gates/worksheet.md) · [`release_gate_auditor.py`](19-governance-and-release-gates/examples/release_gate_auditor.py) |
| **20** | [مشروع منصة تعلّم آلي إنتاجية متكاملة — **Production ML platform project**](20-production-ml-platform-project/README.md) | Colab Notebook | [`production_ml_platform.py`](20-production-ml-platform-project/examples/production_ml_platform.py) |
| **المشروع** | [**مشروع المستوى: منصة قابلة للتوسع لتقديم النماذج — Scalable model serving platform**](project-scalable-model-serving-platform/README.md) | Capstone Project | [`starter/serving_platform.py`](project-scalable-model-serving-platform/starter/serving_platform.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16](16-scalable-serving-and-autoscaling/README.md)
