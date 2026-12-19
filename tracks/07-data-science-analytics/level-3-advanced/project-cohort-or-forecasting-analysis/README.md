[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Cohort or forecasting analysis` | تحليل المجموعات أو التنبؤ بالسلاسل الزمنية

> **المسار:** علم البيانات والتحليل (`Data Science & Analytics`) · **المستوى:** المتقدم (`Advanced`)  
> **الشهادة المقترحة بعد الإنجاز:** [Microsoft Certified: Power BI Data Analyst Associate (PL-300)](https://learn.microsoft.com/en-us/credentials/certifications/data-analyst-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

تريد إدارة النمو والعمليات المالية رؤية متكاملة تجمع بين **استقرار احتفاظ العملاء حسب دفعة الاشتراك (`Cohort Retention & RFM`)** و**تنبؤ الإيراد الشهري القادم (`Time-Series Forecasting`)** مبنية على مستودع بيانات نظيف ومختبر.  
يجمع هذا المشروع مهارات المستوى الثالث: تصميم `Star Schema` في `SQLite`، كتابة `CTEs` ودوال النوافذ، التحقق من عقود الجودة قبل النشر، تطبيق التحقق المتدحرج زمنياً (`Rolling-Origin Backtest`)، وصياغة توصية استبقاء وتخطيط مالي مترابطة.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    WH["Star Schema (SQLite)<br/>dim_customers + fact_transactions"] --> QC{"Data Quality Contract Gate<br/>(FK + Bounds + Freshness)"}
    QC -- "Pass" --> COH["SQL CTE + Window Cohort Retention"]
    QC -- "Pass" --> FC["Rolling-Origin Forecast (MAE / MAPE)"]
    COH --> OUT["Retention & Revenue Forecast Brief"]
    FC --> OUT
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **النمذجة وعقود البيانات:** مستودع `Star Schema` مع فحص تلقائي لمنع السجلات اليتيمة والقيم غير الصالحة قبل الحساب.
2. **تحليل المجموعات وRFM:** حساب مصفوفة الاحتفاظ عبر `SQL Window Functions` وتصنيف العملاء إلى شرائح واضحة.
3. **التنبؤ والتحقق الزمني:** مقارنة نموذج خط الأساس مع التنعيم الأسي عبر `Rolling-Origin Backtest` وحساب `MAPE` دون تسرب مستقبلي.
4. **رؤية سببية وتنفيذية:** توضيح الفرضيات والمخاطر (تغير المزيج أو الموسمية) في ملف `README.md` للمشروع.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية نظيفة وقابلة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وخطوات التطوير.
- [`starter/cohort_forecast_engine.py`](starter/cohort_forecast_engine.py) — نواة المشروع التي تنمذج مستودع SQLite، تتحقق من العقود، تحسب احتفاظ المجموعات بدوال نوافذ SQL، وتنفّذ التنبؤ الزمني.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **نمذجة البيانات وجودة SQL** | 25% | استخدام `Star Schema` و`CTEs` ودوال النوافذ بدقة دون `Fan-out` |
| **تحليل المجموعات وشرائح RFM** | 25% | مصفوفة `Cohort` دقيقة + ربط الشرائح بقرارات استبقاء |
| **التنبؤ الزمني ومنع التسرب** | 30% | استخدام `Rolling-Origin Backtest` ومقاييس `MAE/MAPE` سليمة |
| **عقود الجودة والتوثيق والاختبارات** | 20% | بوابة جودة صلبة واختبارات آلية وتوثيق واضح للنتائج |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على مستودع GitHub منظّم مع `README` احترافي ونتائج ومخرجات قابلة لإعادة الإنتاج.
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)
