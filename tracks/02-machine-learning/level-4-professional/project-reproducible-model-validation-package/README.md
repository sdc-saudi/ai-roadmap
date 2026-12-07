[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع المستوى المحترف — `Reproducible model validation package` | حزمة تحقق قابلة للتكرار للنماذج

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المستوى:** المستوى المحترف (`Professional`)  
> **الشهادة المقترحة بعد الإنجاز:** [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

يمثل هذا المشروع التتويج النهائي لمسار **تعلّم الآلة (`Machine Learning`)**: بناء **حزمة تحقق آلية وقابلة للتكرار (`Reproducible Model Validation Package`)** تعمل كبوابة إصدار (`Release Gate`) لأي نموذج مرشح للإنتاج.

تفحص الحزمة خمسة محاور إلزامية بآلية حتمية: مطابقة إعادة التشغيل ببصمة `SHA-256`، انعدام تسرب الكيانات، جودة التصنيف والمعايرة (`ROC-AUC & Brier`)، العدالة والمتانة (`TPR Gap & Noise Flip Rate`)، واستقرار التوزيع وزمن `p95` لإصدار قرار **`APPROVED`** أو **`BLOCKED`** موثّق بصيغة `JSON`.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    IN["Model + Train/Test + Metadata"] --> G1["1. Reproducibility Replay (SHA-256)"]
    G1 --> G2["2. Zero Entity Leakage Check"]
    G2 --> G3["3. Quality & Calibration (AUC + Brier + p95)"]
    G3 --> G4["4. Fairness & Robustness (TPR Gap + Flip Rate)"]
    G4 --> G5["5. PSI Feature Drift Check"]
    G5 --> OUT{"Release Decision: APPROVED / BLOCKED"}
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **بوابة التكرار الحتمي:** تشغيل التدريب والتوقع مرتين بنفس البذرة والتحقق من التطابق البتّي الكامل وتوثيق `dataset_sha256`.
2. **حراسة التسرب والجودة:** فرض صفر تداخل بين كيانات التدريب والاختبار، وتحقيق عتبات `ROC-AUC` و`Brier Score` وزمن `p95`.
3. **العدالة والمتانة والانحراف:** قياس فجوة `TPR` عبر المجموعات، ومعدل انقلاب التوقعات تحت الضوضاء، ومؤشر `PSI` لكل ميزة.
4. **اختبارات سلبية وإيجابية:** إثبات نجاح الحزمة في اعتماد المرشح النظيف (`APPROVED`) وحجب المرشح ذي التسرب (`BLOCKED`).

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة انطلاق عملية جاهزة للتشغيل والتطوير:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وخطوات التطوير.
- [`starter/validation_package.py`](starter/validation_package.py) — نواة المشروع القابلة للتشغيل مع الاختبارات المدمجة.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **التكرار الحتمي ومنع التسرب** | 25% | تطابق إعادة التشغيل وبصمة `SHA-256` وفحص `zero_leakage` |
| **بوابات الجودة والمعايرة والزمن** | 25% | قياس `ROC-AUC`، و`Brier Score`، و`p95_latency_ms` آلياً |
| **تدقيق العدالة والمتانة والانحراف** | 25% | قياس `TPR Gap`، و`noise_flip_rate`، و`max_psi_drift` |
| **تصميم الحزمة والاختبارات والتوثيق** | 25% | واجهات نظيفة وتغطية حالات الرفض والقبول في `starter/` |

---

## 6. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار تعلّم الآلة (`Machine Learning`)**! لمتابعة التعمق التخصصي في الخريطة:
- [**المسار 03 — التعلّم العميق (`Deep Learning`)**](../../../03-deep-learning/README.md) — الشبكات العصبية العميقة والمحولات (`Transformers`) والتدريب الموزع بإطار `PyTorch`.
- [**المسار 07 — علم البيانات والتحليل (`Data Science & Analytics`)**](../../../07-data-science-analytics/README.md) — تصميم التجارب (`A/B Testing`) والسرد القصصي بالبيانات وحوكمة المؤشرات.
- راجع حالة الشهادات والتقدم في [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md) و[`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md)
