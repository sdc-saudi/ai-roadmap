[⬅️ المحطة السابقة](../11-orchestration-and-scheduled-retraining/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../13-feature-stores-overview/README.md)

---

# المحطة 12 — `Monitoring and drift detection` | المراقبة وكشف انحراف البيانات والنماذج (Drift)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/12-monitoring-and-drift-detection/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — التنسيق وإعادة التدريب المجدول](../11-orchestration-and-scheduled-retraining/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في بيئات الإنتاج الحقيقية قد تعود تسميات الصواب الحقيقية (`Ground Truth Labels`) بعد أيام أو أسابيع، بينما ينهار أداء النموذج صامتاً منذ اليوم الأول بسبب تغيّر توزيع مدخلات المستخدمين (**Data / Covariate Drift**) أو تغيّر توزيع مخرجات النموذج (**Prediction Drift**).  
توفّر المراقبة الإحصائية عبر مؤشرات قياسية مثل **مؤشر استقرار المجتمع (`PSI`)** و**اختبار كولموجوروف-سميرنوف (`KS Test`)** إنذاراً مبكراً قابلاً للأتمتة يربط خط التشغيل بإشعارات الحوادث وإعادة التدريب.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب **مؤشر استقرار المجتمع (`Population Stability Index — PSI`)** عبر سلال التوزيع (`Quantile Bins`) مع معالجة السلال الصفرية.
2. تطبيق **اختبار كولموجوروف-سميرنوف لعيّنتين (`Two-Sample KS Statistic`)** لقياس أقصى مسافة بين دالتي التوزيع التراكمي (`ECDF`).
3. كشف **انحراف التنبؤات (`Prediction Drift`)** عبر مقارنة متوسط الثقة ونسبة التنبؤات الإيجابية مقابل خط الأساس.
4. توليد **حمولة تنبيه منظمة (`Incident Payload`)** تحتوي الميزات المنحرفة والشدة والإجراء المقترح.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار رصد الانحراف وتوليد التنبيهات (Drift Detection Pipeline)

```mermaid
flowchart LR
    REF["Reference Distribution<br/>بيانات التدريب المرجعية"] --> CMP["PSI & KS Calculator"]
    CUR["Production Window<br/>نافذة الإنتاج الحية"] --> CMP
    PRD["Model Predictions<br/>مخرجات النموذج"] --> PCMP["Prediction Shift Check"]
    CMP --> RULE{"PSI >= 0.25 or KS p < 0.01?"}
    PCMP --> RULE
    RULE -- "No" --> OK["HEALTHY"]
    RULE -- "Yes" --> INC["Incident Payload + Retrain Trigger"]
```

### عتبات تفسير `PSI` والقرار التشغيلي

| قيمة `PSI` | التفسير الإحصائي | الإجراء التشغيلي |
| :---: | :--- | :--- |
| `< 0.10` | توزيع مستقر (`No Significant Shift`) | استمرار التشغيل الطبيعي |
| `0.10 – 0.24` | انحراف متوسط (`Moderate Shift`) | تنبيه تحذيري (`WARNING`) وتكثيف المراقبة |
| `>= 0.25` | انحراف حاد (`Major Drift`) | تنبيه حرج (`CRITICAL`) وتحفيز إعادة التدريب |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| القسمة على صفر عند خلو إحدى السلال من عينات الإنتاج | انهيار مهمة المراقبة (`ZeroDivisionError`) أو قيم لانهائية | استخدام تنعيم صغير ثابت مثل `eps = 1e-6` في كل سلة |
| الاعتماد على فحص انحراف ميزة واحدة فقط دون مراقبة مخرجات النموذج | تفويت انحراف المفاهيم (`Concept Drift`) عندما يتغيّر سلوك التنبؤ | الجمع بين فحص خصائص الدخل (`PSI/KS`) ومراقبة التنبؤات معاً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — تحليل أنواع الانحراف (Data Drift vs Concept Drift) واستراتيجيات المراقبة المستمرة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — بناء منظومات مراقبة النماذج واختبارات التوزيعات في الإنتاج.

### ب) مصادر إضافية مختارة
- [Evidently AI — Data & Prediction Drift Guide](https://www.evidentlyai.com/ml-in-production/data-drift) — شرح عملي لمؤشرات PSI وKS وعتبات الإنذار.
- [Google Research — The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — قائمة فحوصات الجاهزية الإنتاجية ومراقبة البيانات والانحراف.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *مراقبة انحراف البيانات والنماذج واكتشاف تدهور الجودة مبكراً.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *إعداد لوحات المراقبة والتنبيهات الآلية في الإنتاج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي التطبيق نافذة مراقبة إنتاجية بحساب `PSI` و`KS` بدقة بالاعتماد على المكتبة القياسية وحدها، مع فحص انحراف التنبؤات وتوليد حمولة حادث `JSON` جاهزة لربطها بأنظمة التنبيه.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/drift_monitoring_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة مراقبة نافذة منزلقة وتصفية الإنذارات الكاذبة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب `PSI` و`KS Statistic` يدوياً والتحقق من عتبات التفسير.
- [ ] فهم الفرق بين `Covariate Drift` و`Prediction Drift` و`Concept Drift`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/drift_monitoring_engine.py`](examples/drift_monitoring_engine.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-orchestration-and-scheduled-retraining/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../13-feature-stores-overview/README.md)
