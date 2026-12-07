[⬅️ المحطة السابقة](../17-metrics-governance/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-stakeholder-communication/README.md)

---

# المحطة 18 — `Decision frameworks` | أطر اتخاذ القرار المبني على البيانات

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + نمذجة قرار + ورقة عمل) |
| **المتطلب السابق** | [المحطة 17 — حوكمة مؤشرات الأداء](../17-metrics-governance/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/decision_scoring_matrix.py`](examples/decision_scoring_matrix.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

البيانات وحدها لا تتخذ القرار؛ بل توفر مدخلات لـ **إطار قرار منضبط** يوازن بين الأثر المتوقع، تكلفة التنفيذ، ومستوى عدم اليقين.  
بدلاً من الانجراف وراء «صاحب الصوت الأعلى في الاجتماع (`HiPPO`)»، تجمع الفرق المتقدمة بين ترتيب **`RICE`**، وشجرة **القيمة المتوقعة (`Expected Value — EV`)** عبر سيناريوهات (`Best / Base / Worst`)، وتصنيف القرارات إلى **أبواب ذات اتجاهين (قابلة للعكس)** مقابل **أبواب ذات اتجاه واحد (تستوجب `Pre-Mortem`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق معادلة **`RICE`** لترتيب المبادرات المتنافسة موضوعياً بدمج الوصول والأثر والثقة والجهد.
2. حساب **صافي القيمة المتوقعة (`Expected Net Value`)** عبر أوزان احتمالية للسيناريوهات الثلاثة بدلاً من التفاؤل الأحادي.
3. تصنيف القرارات إلى **قابلة للعكس السريع (`Two-Way Door`)** مقابل **صعبة التراجع (`One-Way Door`)** وتحديد مستوى التمحيص المناسب.
4. إجراء تحليل **ما قبل الوفاة (`Pre-Mortem`)** لكشف نقاط الفشل القاتلة قبل توقيع الميزانية.

---

## 3. الشرح المفاهيمي والتقني المركز

### منظومة تقييم القرارات تحت عدم اليقين

```mermaid
flowchart TD
    PROP["مبادرة مقترحة + سيناريوهات"] --> EV["1. حساب Expected Net Value & RICE"]
    EV --> DOOR{"2. نوع القرار؟"}
    DOOR -- "Two-Way Door<br/>(قابل للعكس)" --> PILOT["تنفيذ سريع + قياس عبر اختبار A/B"]
    DOOR -- "One-Way Door<br/>(صعب التراجع)" --> PM["تحليل Pre-Mortem + تخفيف المخاطر"]
```

### مقارنة الأطر الثلاثة ومجال استخدامها

| الإطار | المعادلة أو المبدأ | ماذا يمنع؟ |
| :--- | :--- | :--- |
| **`RICE Score`** | `(Reach × Impact × Confidence) / Effort` | المشاريع البراقة التي تستغرق أشهراً بأثر محدود |
| **`Expected Value (EV)`** | `Σ(P_i × Return_i) - Cost` | المقامرة بأفضل سيناريو متفائل مع تجاهل خسارة السيناريو الأسوأ |
| **`One-Way vs Two-Way Door`** | تدرّج سرعة التنفيذ حسب كلفة التراجع | الشلل التحليلي في قرارات سهلة العكس، أو التهور في قرارات مصيرية |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تقييم المبادرة برقم السيناريو المتفائل فقط (`Best Case`) | تفوق مشاريع عالية المخاطرة على مبادرات مضمونة العائد | حساب القيمة المرجحة باحتمالات `Best / Base / Worst` |
| فرض لجان وموافقات طويلة على تغيير نص أو تجربة قابلة للعكس خلال ساعة | بطء شديد في التعلم وإضاعة فرص تحسين سهلة | تسريع القرارات القابلة للعكس (`Two-Way Doors`) وحصر التمحيص الثقيل بالقرارات الصعبة (`One-Way Doors`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Intercom — RICE: Simple Prioritization for Product Managers](https://www.intercom.com/blog/rice-simple-prioritization-for-product-managers/) — المقال المرجعي الأصلي لشرح معادلة RICE وتقدير درجات الثقة والأثر.
- [Atlassian — Prioritization Frameworks Guide](https://www.atlassian.com/agile/product-management/prioritization-framework) — دليل عملي للمفاضلة بين المبادرات بناءً على القيمة والجهد والمخاطر.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Python Data Science: EDA, A/B Testing & BI](https://www.youtube.com/watch?v=FTpmwX94_Yo) *(EN)* — *تحويل الأدلة التجريبية ومؤشرات الأداء إلى قرارات قابلة للقياس.*
- [freeCodeCamp.org — Statistics Full University Course](https://www.youtube.com/watch?v=xxpc-HPKN28) *(EN)* — *تقدير القيمة المتوقعة والمخاطر الإحصائية قبل القرار.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

يحسب السكربت مصفوفة القرار للمقترحات الثلاثة بحساب `RICE`، و`Expected Net Value`، ومضاعف العائد `ROI`، ثم يحدد تلقائياً بوابة الحوكمة (`FAST_PILOT` مقابل `PRE_MORTEM_REQUIRED`).

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جداول التحليل والقرار.
2. شغّل أداة التدقيق والنمذجة البرمجية محلياً:
   ```bash
   python3 examples/decision_scoring_matrix.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب تحليل الحساسية الاحتمالية (`Sensitivity Check`) وتعبئة ورقة القرار (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب `RICE` و`Expected Net Value` وتصنيف القرار بوصفه `One-Way` أو `Two-Way Door`.
- [ ] الالتزام بتحقق مجموع الاحتمالات (`1.0`) وإجراء `Pre-Mortem` عند الحاجة.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/decision_scoring_matrix.py`](examples/decision_scoring_matrix.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-metrics-governance/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-stakeholder-communication/README.md)
