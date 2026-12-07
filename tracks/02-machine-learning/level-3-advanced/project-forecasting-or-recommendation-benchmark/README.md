[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Forecasting or recommendation benchmark` | مشروع معياري للتنبؤ أو التوصية

> **المسار:** تعلّم الآلة (`Machine Learning`) · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الشهادة المقترحة بعد الإنجاز:** [AWS Certified Machine Learning Engineer – Associate (MLA-C01)](https://aws.amazon.com/certification/certified-machine-learning-engineer-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

تواجه الأنظمة الإنتاجية المتقدمة تحديين لا ينطبق عليهما التقسيم الجدولي العشوائي: **التنبؤ الزمني بالطلب (`Demand Forecasting`)** و**التوصية الشخصية (`Personalized Recommendation`)**.

يوفر هذا المشروع **منصة قياس معيارية مزدوجة (`Benchmark Runner`)** تنفّذ التقييم الزمني المتوسع (`Expanding Rolling-Origin CV`) بمقارنة `SeasonalNaive` و`HoltWinters`، وتنفيذ التوصية بحجز المستخدم (`Per-User Holdout`) لمقارنة `Popularity` مع `MatrixFactorizationSGD`.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    M1["مسار السلاسل الزمنية"] --> RO["Rolling-Origin Splits (5 نوافذ)"]
    RO --> TS["SeasonalNaive vs Holt-Winters (MAE / MASE)"]
    M2["مسار التوصية"] --> UH["Per-User Holdout Split"]
    UH --> REC["Popularity vs MatrixFactorizationSGD (Recall@5 / NDCG@5)"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **التقييم الزمني النزيه:** تشغيل `5` نوافذ زمنية متدحرجة على الأقل مع التحقق من تحقيق `Holt-Winters` لدرجة `MASE < 0.80`.
2. **تقييم التوصية المرتّبة:** استبعاد عناصر التدريب من المرشحين وحساب `Recall@5` و`NDCG@5` مقابل خط أساس الشعبية.
3. **معالجة الحالات الحدية:** إدراج اختبارات لحالات البداية الباردة (`Cold-Start`) أو السلاسل القصيرة في التطوير التالي.
4. **اختبارات ذاتية:** تشغيل ملف البداية ببايثون القياسية واجتياز كافة التحققات الكمية.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة انطلاق عملية جاهزة للتشغيل والتطوير:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وخطوات التطوير.
- [`starter/benchmark_ts_rec.py`](starter/benchmark_ts_rec.py) — نواة المشروع القابلة للتشغيل مع الاختبارات المدمجة.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **صحة التقسيم ومنع تسرب المستقبل/المستخدم** | 30% | التزام صارم بالتقييم المتدحرج وحجز العناصر لكل مستخدم |
| **دقة النماذج وتفوقها على خطوط الأساس** | 30% | تفوق كمي واضح في `MASE` و`Recall@5` و`NDCG@5` |
| **تحليل المتانة وحالات البداية الباردة** | 20% | اختبار الأداء تحت الضوضاء أو المستخدمين قليلي التفاعل |
| **جودة الكود والتوثيق** | 20% | تنظيم نظيف ووضوح النتائج القابلة لإعادة التشغيل |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع مع اختيار التعمق في أحد المسارين (أو كليهما) وإضافة رسوم وجداول أداء على GitHub.
- [ ] تحقيق كافة معايير التقييم الذاتي (`>= 80/100`).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)
