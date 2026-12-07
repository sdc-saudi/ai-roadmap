[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع المستوى المحترف — `Scalable model serving platform` | منصة قابلة للتوسع لتقديم النماذج

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المستوى:** المحترف (`Professional`)  
> **الشهادة المقترحة بعد الإنجاز:** [Google Cloud Professional Machine Learning Engineer](https://cloud.google.com/learn/certification/machine-learning-engineer) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

يمثل هذا المشروع التتويج النهائي لمسار **النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**: بناء **منصة تقديم نماذج قابلة للتوسع وعالية الاعتمادية (`Scalable Model Serving Platform`)** تجمع بين الحوكمة قبل النشر (`Release Gates`)، التقديم المجمع وتوسع النسخ التلقائي (`Micro-Batching + HPA`)، الاسترداد متعدد المناطق ومراقبة احتراق ميزانية الأخطاء (`Multi-Region DR + Canary Auto-Rollback`)، وتحسين التكلفة لكل مليون تنبؤ (`FinOps Pareto Optimization`).

---

## 2. المعمارية المقترحة (Architecture)

```mermaid
flowchart LR
    CAB["1. Release Gate Auditor<br/>(Accuracy · Drift · Security · DR · FinOps)"] --> REG["2. Model Registry<br/>(Stable + Canary)"]
    REG --> HPA["3. Dynamic Micro-Batcher + HPA<br/>(Scale 2..12 with Cooldown)"]
    HPA --> DR["4. Multi-Region Health & Burn Monitor<br/>(RTO/RPO + Canary Auto-Rollback)"]
    DR --> FIN["5. FinOps Cost & SLO Report<br/>($/1M Predictions · p95)"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **بوابة الإطلاق قبل الترقية:** حظر ترقية أي نسخة نموذج ما لم تجتز البوابات الخمس (الدقة، أساس الانحراف، الأمن، تمرين التراجع، وسقف التكلفة).
2. **التقديم المجمع والتوسع التلقائي:** معالجة موجة حمل متغيرة مع التزام الكمون `p95 <= 160ms` ومنع تذبذب النسخ عبر `Cooldown`.
3. **الاعتمادية والتعافي من الكوارث:** اختبار تحويل فوري لمنطقة احتياطية ضمن `RTO <= 30s` وتراجع كناري تلقائي عند تدهور الأخطاء.
4. **تقارير الأداء وFinOps:** حساب تكلفة المليون تنبؤ (`Cost / 1M`) ومعدل احتراق ميزانية الأخطاء مع توثيق تشغيلي نظيف.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية متكاملة وقابلة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل وخطوات التوسيع.
- [`starter/serving_platform.py`](starter/serving_platform.py) — نواة المنصة تجمع مدقق بوابات الإطلاق، متحكم التوسع (`HPA`)، محاكي التعافي والكناري، وحاسبة `FinOps`.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **التوسع التلقائي والتجميع الدفعي (`HPA`)** | 30% | استيفاء سقف الكمون (`p95 SLO`) عبر موجة الذروة مع استقرار الهبوط |
| **الاعتمادية والتعافي (`DR & Rollback`)** | 25% | التحويل متعدد المناطق ضمن `RTO/RPO` وتراجع الكناري التلقائي |
| **الحوكمة وبوابات الإطلاق (`Release Gates`)** | 25% | حظر النسخ غير المطابقة وتوليد سجل تدقيق موثّق |
| **تحسين التكلفة (`FinOps`) والتوثيق** | 20% | قياس `$/1M` واختيار إعداد أمثل على حد باريتو + `README` واضح |

---

## 6. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**! يمكنك توثيق الإنجاز في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومتابعة المسار التكميلي الموصى به:
- [**المسار 01 — هندسة الذكاء الاصطناعي (`AI Engineering`)**](../../../01-ai-engineering/README.md) — تصميم أنظمة النماذج اللغوية الكبيرة، خطوط الاسترجاع (`RAG`)، الوكلاء، والتقييم الإنتاجي المتقدم.

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md)
