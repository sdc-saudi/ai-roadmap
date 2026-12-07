[⬅️ المحطة السابقة](../09-data-storytelling/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-ab-testing-and-kpi-analysis/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-time-series-analysis/README.md)

---

# المحطة 10 — `Analytical project workflow` | منهجية إدارة المشاريع التحليلية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/10-analytical-project-workflow/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 09 — سرد القصص بالبيانات](../09-data-storytelling/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reproducible_workflow_runner.py`](examples/reproducible_workflow_runner.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المشاريع التحليلية العشوائية—مثل ملف `analysis_final_v3_NEW.ipynb` الذي يعتمد على خلايا متفرقة وإعدادات مكتوبة داخل الكود—تفشل عند إعادة التشغيل أو تسليمها لزميل آخر.  
تحوّل **منهجية المشاريع التحليلية الاحترافية** التحليل إلى مسار منضبط مدفوع بملف إعدادات (`Config-Driven`)، وبنية مجلدات قياسية، وتحقق آلي من المدخلات (`Contract Gate`)، وبصمات تشفير (`SHA-256`) تضمن تطابق النتائج تماماً عند كل تشغيل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنظيم مشروع التحليل في بنية معيارية تفصل البيانات الخام، الإعدادات، التحويلات، والتقارير.
2. استخلاص الإعدادات والعتبات في ملف `JSON / Config` منفصل بدلاً من كتابة الأرقام السحرية داخل المنطق.
3. بناء بصمات تحقق (`SHA-256`) للإعدادات والبيانات والمخرجات لإثبات قابلية إعادة الإنتاج (`Reproducibility`).
4. إصدار بيان تشغيل (`Run Manifest`) يوثّق ظروف التحليل لكل قرار يرفع للإدارة.

---

## 3. الشرح المفاهيمي والتقني المركز

### هيكل المشروع التحليلي القياسي ومسار التشغيل

```mermaid
flowchart LR
    CFG["config.json<br/>(Seed, Thresholds, Window)"] --> ING["1. Ingest<br/>Data Hash"]
    ING --> VAL["2. Validate<br/>Min Sample & Schema Gate"]
    VAL --> ANA["3. Analyze<br/>KPIs & IQR Outliers"]
    ANA --> MAN["4. Export Manifest<br/>Config + Data + Result SHA-256"]
```

### هيكل المجلدات الموصى به (Cookiecutter-Inspired)

| المجلد / الملف | المسؤولية | القاعدة الصارمة |
| :--- | :--- | :--- |
| `data/raw/` | لقطة البيانات الأصلية | **للقراءة فقط** (يُمنع تعديلها يدوياً) |
| `configs/` | ملفات إعدادات JSON/YAML (`seed`، `iqr_k`) | توثّق كل فرضية وعتبة بوضوح |
| `src/` | وحدات التنظيف، SQL، والحسابات المختبرة | لا تُحشر في خلايا Notebook متكررة |
| `reports/` | الملخصات النهائية وبيان التشغيل (`manifest.json`) | مرتبطة ببصمة الإصدار والتاريخ |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تعديل ملف البيانات الخام يدوياً في Excel قبل استيراده | يستحيل تكرار النتيجة بعد شهر أو تتبع سبب تغير الرقم | الإبقاء على البيانات الخام جامدة وتطبيق كل تعديل برمجياً |
| تشغيل الخلايا بترتيب عشوائي داخل Notebook (`Out-of-Order Execution`) | نتائج غير قابلة للتكرار وتتعطل عند إعادة التشغيل من البداية | فصل الدوال في وحدات واختبار التشغيل الكامل `Restart & Run All` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Cookiecutter Data Science — Project Structure](https://cookiecutter-data-science.drivendata.org/) — المعيار المفتوح لتنظيم مشاريع علم البيانات القابلة للصيانة والتكرار.
- [Python `dataclasses` & `hashlib` Documentation](https://docs.python.org/3/library/dataclasses.html) — المرجع القياسي لهيكلة الإعدادات الصارمة وتوليد بصمات التشفير.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Ultimate Data Analyst Bootcamp](https://www.youtube.com/watch?v=wQQR60KtnFY) *(EN)* — *سير عمل مشروع تحليل بيانات متكامل من الاستعلام حتى التوصية.*
- [freeCodeCamp.org — Python Data Science: EDA, A/B Testing & BI](https://www.youtube.com/watch?v=FTpmwX94_Yo) *(EN)* — *تنظيم المشاريع التحليلية وجعل نتائجها قابلة لإعادة الإنتاج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يدير السكربت خط تحليل من 4 مراحل يقوده `AnalysisConfig` مقروء من JSON، ويتحقق من جودة العينة، ثم يثبت عبر تشغيلين مستقلين أن بصمات `config_hash` و`data_hash` و`result_hash` متطابقة بايت-ببايت.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/reproducible_workflow_runner.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — دعم إعدادات `key=value` وإضافة فحص حساسية العتبة في بيان التشغيل (`Manifest`) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فصل الإعدادات والعتبات عن منطق الحساب في ملف Config واضح.
- [ ] ضمان تطابق المخرجات والبصمات (`SHA-256`) عند إعادة التشغيل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/reproducible_workflow_runner.py`](examples/reproducible_workflow_runner.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../09-data-storytelling/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [🏁 مشروع المستوى](../project-ab-testing-and-kpi-analysis/README.md) · [المحطة التالية ➡️](../../level-3-advanced/11-time-series-analysis/README.md)
