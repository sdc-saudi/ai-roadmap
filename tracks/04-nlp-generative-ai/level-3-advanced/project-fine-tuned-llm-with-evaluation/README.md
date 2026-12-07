[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Fine-tuned LLM with evaluation` | نموذج لغوي مضبوط بدقة مع تقييم شامل

> **المسار:** اللغة والذكاء التوليدي (`NLP & Generative AI`) · **المستوى:** المتقدم (`Advanced`)  
> **الشهادة المقترحة بعد الإنجاز:** [Databricks Certified Generative AI Engineer Associate](https://www.databricks.com/learn/certification/genai-engineer-associate) *(الحالة: موثّقة ✅ — راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

ضبط نموذج لغوي على بيانات مجال متخصص دون حزمة تقييم شاملة قد يُحسّن أسلوب الإجابة على حساب الهلوسة أو التحيّز أو فقدان الدقة في لغة أخرى.  
يبني هذا المشروع **خط ضبط دقيق بتقنية `LoRA / PEFT` متبوعاً ببوابة تقييم صارمة** تقيس قبل وبعد الضبط: نسبة توفير المعاملات، تحسن دقة المجال (`Domain F1`)، انخفاض الهلوسة (`Hallucination Rate`)، وتكافؤ الأداء بين العربية والإنجليزية (`Fairness Gap <= 5%`) مع خلوّ تام من تسرب `PII`.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    DATA["Curated Domain + Safety Dataset"] --> LORA["PEFT / LoRA Training<br/>(Frozen W_0 + Low-Rank A, B)"]
    LORA --> MERGE["Merged Weights / Adapter"]
    MERGE --> EVAL["Multi-Axis Eval Suite<br/>Domain F1 · Hallucination · Subgroup Gap · PII"]
    EVAL --> GATE{"All Gates Passed?"}
    GATE -- "Yes" --> APP["APPROVED Release"]
    GATE -- "No" --> BLK["BLOCKED: Iterate Data / Hyperparams"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **التدريب بكفاءة (`PEFT / LoRA`):** تجميد الأوزان الأساسية وتدريب مصفوفات منخفضة الرتبة مع توثيق `rank`، `alpha`، ونسبة التوفير.
2. **مقارنة قبل/بعد الضبط (`Base vs Tuned`):** إثبات تفوق النسخة المضبوطة على `Base Model` بمقياس `Domain F1`.
3. **بوابات الهلوسة والسلامة:** التحقق من هبوط معدل الهلوسة (`<= 10%`) وصفر تسريب PII.
4. **الإنصاف ثنائي اللغة:** بقاء الفجوة بين الشرائح اللغوية (`ar` مقابل `en`) ضمن الحد المسموح (`<= 5%`).

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية عملية جاهزة للتشغيل والتطوير:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل وخطوات التطوير.
- [`starter/lora_eval_pipeline.py`](starter/lora_eval_pipeline.py) — نواة تدريب `LoRA` وبوابة التقييم متعددة المحاور.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **تنفيذ وتوثيق LoRA / PEFT** | 30% | كفاءة المعاملات، ثبات التدريب، وتوثيق الإعدادات |
| **تحسن جودة المجال مقارنة بالأساس** | 25% | قياس كمي واضح لرفع `Domain F1` أو جودة الإخراج |
| **اختبارات الهلوسة والسلامة والتحيز** | 25% | التزام بالمصدر + `0` تسرب PII + فجوة شرائح `<= 5%` |
| **هيكلة المشروع والتوثيق** | 20% | وضوح الكود، نجاح الاختبارات، وتقرير النتائج |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على GitHub مع مقارنة رقمية واضحة بين النموذج الأساسي والنموذج المضبوط.
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)
