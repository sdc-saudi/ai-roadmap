[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المحطات:** `17` – `20` · **المشروع الختامي:** [`project-reproducible-model-validation-package`](project-reproducible-model-validation-package/README.md)

ينقل هذا المستوى مهارات تعلّم الآلة إلى **الجاهزية الإنتاجية الكاملة**: خطوط المعالجة والتدريب الفعّالة عبر `Polars` و`ONNX Runtime` مع حوكمة الأثر الموضعي (`SHA-256` و`MLflow 3.x SQLite` المعزول)، وحوكمة النماذج والامتثال لنظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`) وإطار `NIST AI RMF`، ومراقبة انحراف البيانات (`PSI / KS`) وبوابات التحقق الإنتاجي، وصولاً إلى دراسة الحالة الشاملة ومشروع حزمة التحقق الإنتاجية.

> **ملاحظة معمارية (تتبّع التجارب المركزي):** دُمِجت مهارات قابلية التكرار الموضعية وبصمات `SHA-256` وتسجيل `MLflow` المعزول مباشرةً في [المحطة 17 — التدريب الفعّال وخطوط المعالجة](17-efficient-training-and-pipelines/README.md)، بينما تغطي [المحطة 06 في مسار النشر وعمليات التعلّم الآلي (`08-mlops-deployment`)](../../08-mlops-deployment/level-2-intermediate/06-experiment-tracking/README.md) خوادم تتبع التجارب المركزية وسجل النماذج المؤسسي وربطها بخطوط `CI/CD`.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **17** | [التدريب الفعّال وخطوط المعالجة — **Efficient training and pipelines**](17-efficient-training-and-pipelines/README.md) | Colab Notebook | [`modular_ml_pipeline.py`](17-efficient-training-and-pipelines/examples/modular_ml_pipeline.py) |
| **18** | [حوكمة النماذج والتدقيق — **Model governance and audit**](18-model-governance-and-audit/README.md) | Case Study Worksheet | [`worksheet.md`](18-model-governance-and-audit/worksheet.md) · [`governance_audit_scorer.py`](18-model-governance-and-audit/examples/governance_audit_scorer.py) |
| **19** | [التحقق من النماذج في بيئة الإنتاج — **Production model validation**](19-production-model-validation/README.md) | Colab Notebook | [`production_validation_drift.py`](19-production-model-validation/examples/production_validation_drift.py) |
| **20** | [دراسة حالة شاملة لتعلّم الآلة — **End-to-end ML case study**](20-end-to-end-ml-case-study/README.md) | Colab Notebook | [`e2e_churn_case_study.py`](20-end-to-end-ml-case-study/examples/e2e_churn_case_study.py) |
| **المشروع** | [**مشروع المستوى: حزمة تحقق قابلة للتكرار للنماذج — Reproducible model validation package**](project-reproducible-model-validation-package/README.md) | Capstone Project | [`starter/validation_package.py`](project-reproducible-model-validation-package/starter/validation_package.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 17](17-efficient-training-and-pipelines/README.md)
