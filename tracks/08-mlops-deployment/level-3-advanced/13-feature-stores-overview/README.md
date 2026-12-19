[⬅️ المحطة السابقة](../12-monitoring-and-drift-detection/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../14-security-and-secrets-management/README.md)

---

# المحطة 13 — `Feature stores overview` | مدخل إلى مخازن الخصائص (Feature Stores)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/13-feature-stores-overview/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — المراقبة وكشف انحراف البيانات والنماذج](../12-monitoring-and-drift-detection/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

من أخطر مشاكل مشاريع التعلّم الآلي اختلاف طريقة حساب الخصائص في دفاتر التدريب عن طريقة حسابها في خدمة الاستدلال الحية (**Training-Serving Skew**)، أو تسرب قيم مستقبلية إلى لحظة التدريب (**Target / Time Leakage**).  
يحل **مخزن الخصائص (`Feature Store`)** هذه المشكلة بتعريف الخصائص مرة واحدة مع توفير مسارين متزامنين: **مخزن غير متصل (`Offline Store`)** يدعم الربط الزمني الدقيق (`Point-in-Time As-Of Join`) للتدريب، و**مخزن متصل (`Online Store`)** منخفض الكمون للاستدلال الفوري مع فحص الصلاحية الزمنية (`TTL`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء نموذج مزدوج (**`Offline + Online Feature Store`**) فوق قاعدة بيانات `SQLite` دون تعقيد خارجي.
2. تنفيذ **الربط الزمني الدقيق (`Point-in-Time / As-Of Join`)** الذي يجلب أحدث قيمة للخاصية قبل أو عند طابع الحدث فقط (`event_ts <= label_ts`).
3. التحقق من حداثة الخصائص في المخزن المتصل عبر فحص **مدة الصلاحية (`TTL Staleness Check`)**.
4. فحص التكافؤ بين قيم التدريب والتقديم (`Parity Verification`) لمنع `Training-Serving Skew`.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية مخزن الخصائص المزدوج (Dual Offline / Online Store)

```mermaid
flowchart LR
    EVT["Timestamped Feature Events"] --> OFF["Offline Store<br/>History Table (SQLite)"]
    EVT --> ONL["Online Store<br/>Latest Materialized Row"]
    LBL["Training Labels (entity, label_ts)"] --> PIT["Point-in-Time Join<br/>(event_ts <= label_ts)"]
    OFF --> PIT
    ONL --> TTL["Online Lookup + TTL Guard"]
    PIT --> TRN["Leakage-Free Training Set"]
    TTL --> SRV["Low-Latency Serving"]
```

### مقارنة بين المخزن غير المتصل والمخزن المتصل

| المحور | المخزن غير المتصل (`Offline Store`) | المخزن المتصل (`Online Store`) |
| :--- | :--- | :--- |
| **الغرض الأساسي** | بناء مجموعات التدريب وإعادة التدريب التاريخية | تغذية نموذج الإنتاج أثناء الطلب الحي |
| **نوع الاستعلام** | استعلامات زمنية (`Point-in-Time As-Of Join`) | قراءة مفتاح-قيمة فورية (`Key Lookup by entity_id`) |
| **الاحتفاظ بالبيانات** | سجل تاريخي كامل لكل التغييرات عبر الزمن | أحدث قيمة فقط مع طابع التحديث و`TTL` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام أحدث جدول خصائص عند تدريب أحداث قديمة | تسرب بيانات المستقبل (`Data Leakage`) ونتائج تدريب وهمية تنهار في الإنتاج | إلزام خط التدريب باستعلام `As-Of` مقيّد بالشرط `event_ts <= label_ts` |
| قبول قيمة مخزّنة في المخزن المتصل (`Online Store`) دون فحص عمرها | قرارات مبنية على رصيد أو سلوك منتهي الصلاحية بعد توقف خط التحديث | تخزين `ttl_seconds` والتحقق من `now_ts - event_ts <= ttl_seconds` عند كل قراءة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Tecton — What Is a Feature Store?](https://www.databricks.com/blog/what-is-a-feature-store) — شرح معمّق لمشكلة `Point-in-Time Correctness` ومنع `Training-Serving Skew`.
- [Feast Official Docs — Open-Source Feature Store](https://docs.feast.dev/) — التوثيق الرسمي لمخازن الخصائص وتوحيد الخصائص بين التدريب والاستدلال.

### ب) مصادر إضافية مختارة
- [Feast Documentation — Feature Store Concepts](https://docs.feast.dev/) — البنية المرجعية لمخازن الخصائص المفتوحة المصدر وواجهات Offline/Online.
- [Tecton — What Is a Feature Store?](https://www.databricks.com/blog/what-is-a-feature-store) — شرح معمّق لمشكلة `Point-in-Time Correctness` ومنع `Training-Serving Skew`.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Machine Learning (قائمة تشغيل شاملة، 106 دروس)](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) *(EN)* — *شرح منهجي لخوارزميات تعلّم الآلة والتقييم والتحقق والإحصاء التطبيقي.*
- [freeCodeCamp.org — SQL Tutorial (Full Database Course)](https://www.youtube.com/watch?v=HXV3zeQKqGY) *(EN)* — *إتقان الاستعلامات وتصميم قواعد البيانات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني المثال مخزن خصائص مزدوجاً فوق `sqlite3` في الذاكرة (`:memory:`) يدعم تسجيل الأحداث التاريخية، الربط الزمني `As-Of` الخالي من التسرب، التحديث إلى المخزن المتصل، وكشف الخصائص المنتهية (`Stale Features`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/sqlite_feature_store.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة التحقق من تكافؤ القيم وإرجاع قيمة افتراضية آمنة عند انتهاء TTL (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم كيف يمنع `Point-in-Time Join` تسرب معلومات المستقبل في التدريب.
- [ ] التمييز بين وظيفة `Offline Store` ووظيفة `Online Store` وفحص `TTL`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/sqlite_feature_store.py`](examples/sqlite_feature_store.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-monitoring-and-drift-detection/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../14-security-and-secrets-management/README.md)
