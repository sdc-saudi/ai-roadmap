[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `CI/CD model deployment` | نشر آلي للنموذج عبر CI/CD

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المستوى:** المتوسط (`Intermediate`)  
> **الشهادة المقترحة بعد الإنجاز:** [AWS Certified Cloud Practitioner (Cloud Fundamentals)](https://aws.amazon.com/certification/certified-cloud-practitioner/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

الاعتماد على خطوات يدوية لنقل النموذج من التجربة إلى الخادم يفتح الباب أمام نشر نماذج أضعف، فقدان مصدر البيانات، أو إسقاط الخدمة أثناء التحديث.  
يدمج هذا المشروع مهارات المستوى الثاني بالكامل لبناء **خط تسليم ونشر آلي متكامل (`End-to-End CI/CD Model Deployment`)**: يتتبع التجارب في `SQLite`، ويؤرخ البيانات والنماذج ببصمات `SHA-256`، ويمرر المرشح عبر بوابة منع التراجع ضد النموذج البطل، ثم يرقّيه في `Model Registry` ويطلقه سحابياً بأسلوب `Blue/Green` مع تراجع آلي عند أي خلل.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    EXP["1. SQLite Tracker<br/>Log Params, Metrics, SHA-256"] --> VER["2. Content Version Store<br/>Dataset + Model Lineage"]
    VER --> CI{"3. CI Regression Gate<br/>Challenger vs Champion"}
    CI -- "Fail" --> STOP["Block Release"]
    CI -- "Pass" --> REG["4. Model Registry FSM<br/>Staging -> Production (@champion)"]
    REG --> BG["5. Cloud Blue/Green Rollout<br/>Readiness Probe + Auto-Rollback"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **تتبع التجارب والإصدارات:** تسجيل كل تشغيل في `SQLite` وحفظ لقطة البيانات والأوزان في مخزن معنون بالمحتوى (`SHA-256`) مع سلسلة النسب.
2. **بوابة CI ضد البطل (`Champion Gate`):** مقارنة المقاييس وزمن الاستجابة تلقائياً وإيقاف أي مرشح متراجع قبل وصوله للسجل.
3. **إدارة السجل والمؤشرات:** ترقية منضبطة (`Staging -> Production`) مع بيانات الاعتماد وتحديث مؤشر `@champion`.
4. **النشر السحابي دون توقف والتراجع:** إطلاق `Blue/Green` محكوم بمجس الجاهزية مع اختبار تراجع آلي يعيد النسخة السابقة عند الفشل.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة انطلاق عملية جاهزة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وخطوات التطوير.
- [`starter/deploy_pipeline.py`](starter/deploy_pipeline.py) — خط النشر المتكامل بمكتبات Python 3.12 القياسية مع اختبارات المسار الناجح ومسار الرفض والتراجع.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **تتبع التجارب وإصدار المحتوى** | 25% | قاعدة بيانات للتجارب وبصمات `SHA-256` غير قابلة للتكرار وسلسلة نسب كاملة |
| **بوابات CI ومنع التراجع** | 25% | فحص السلوك ومقارنة المرشح بالبطل في الدقة والكمون |
| **سجل النماذج والترقية الآمنة** | 25% | فرض حالة `Staging` والاعتماد وتحديث `@champion` وأرشفة السابق |
| **النشر السحابي والتراجع الآلي** | 25% | إطلاق `Blue/Green` بصفر انقطاع واختبار التراجع عند فشل المجس أو الأخطاء |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على GitHub مع ملف سير عمل `GitHub Actions` وتقرير خط النشر.
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)
