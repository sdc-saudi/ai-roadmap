[⬅️ المحطة السابقة](../18-decision-frameworks/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-analytics-product/README.md)

---

# المحطة 19 — `Stakeholder communication` | التواصل مع أصحاب المصلحة

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 40 دقيقة (قراءة + تدقيق مذكرات + ورقة عمل) |
| **المتطلب السابق** | [المحطة 18 — أطر اتخاذ القرار المبني على البيانات](../18-decision-frameworks/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/executive_memo_auditor.py`](examples/executive_memo_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الفرق بين محلل بيانات بارع تقنياً وبين قائد تحليلات مؤثر يظهر في **غرفة الاجتماع مع أصحاب المصلحة (`Stakeholders`)**.  
أصحاب المصلحة غير التقنيين لا يبحثون عن تفاصيل قيمة الدلالة (`p-value`) أو معاملات الاختبار الإحصائي؛ بل يحتاجون إلى **مذكرة قرار صريحة (`Decision Memo`)**: تبدأ بالتوصية والأثر المالي (`BLUF`)، وتفصح بأمانة عن هامش الثقة والمخاطر، وتحترم نزاهة الرسوم البيانية، وتختم بطلب قرار وموعد واضح.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق معيار **الخلاصة أولاً (`BLUF`)** وتقديم التوصية والعائد المالي في أول جملتين من الرسالة.
2. ترجمة المقاييس الإحصائية (`p-value` و`Welch t`) إلى لغة أعمال صافية مع الحفاظ على أمانة حدود الثقة (`95% CI`).
3. صياغة **طلب قرار صريح (`Clear Ask`)** يحدد المسؤول والموعد النهائي وتبعات عدم التنفيذ.
4. تدقيق الرسوم والمذكرات التنفيذية بمقياس موضوعي من `100` نقطة قبل الإرسال.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار تكييف الرسالة حسب صاحب المصلحة

```mermaid
flowchart LR
    TECH["Deep Technical Analysis<br/>(SQL, Bootstrap, Causal DiD)"] --> FILT{"Audience Alignment"}
    FILT -- "C-Suite / VP" --> EXEC["1-Page BLUF Memo<br/>(Decision + SAR Impact + Owner + Risk)"]
    FILT -- "Product / Growth" --> PM["Actionable Segment Insights<br/>(Funnel Drop-off + Next Experiment)"]
    FILT -- "Engineering" --> ENG["Data Contract & Metric Spec<br/>(Appendix + SQL Lineage)"]
```

### ترجمة لغة المحلل إلى لغة أصحاب القرار

| عبارة المحلل (تقنية صرفة) | الترجمة التنفيذية الموصى بها |
| :--- | :--- |
| *"رفضنا الفرضية الصفرية عند قيمة p=0.004 على الشريحة."* | *"التجربة ترفع الإيراد السنوي بمقدار `420 ألف ريال` بدرجة ثقة عالية؛ نوصي بالإطلاق الخميس."* |
| *"توزيع الفواتير ملتوٍ لليمين وبذيل طويل."* | *"معظم الطلبات تدور حول `250 ريالاً`، لكن صفقات الشركات الكبرى ترفع المتوسط العام؛ سنعتمد الوسيط."* |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| إغراق الإدارة بمصطلحات إحصائية في الفقرة الافتتاحية | يفقد أصحاب القرار التركيز ويؤجلون القرار أو يتجاهلونه | نقل التفاصيل الإحصائية إلى قسم `Appendix` وإبراز الأثر والتوصية في المقدمة |
| إنهاء التقرير بعبارة «للإحاطة والاطلاع» دون طلب محدد | يضيع التحليل دون تنفيذ فعلي على أرض الواقع | تحديد صانع القرار، والقرار المطلوب (`Approve / Hold`)، والموعد النهائي صراحة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Storytelling with Data — Communicating with Executives](https://www.storytellingwithdata.com/) — أفضل الممارسات لعرض البيانات وكتابة الملخصات الواضحة للقيادات.
- [Data-to-Viz — Caveats & Visual Integrity](https://www.data-to-viz.com/) — دليل مرجعي لتجنب أخطاء التضليل البصري في المخططات التنفيذية.


### ج) شروحات فيديو مختارة (YouTube)
- [Alex The Analyst — Ultimate Data Analyst Bootcamp](https://www.youtube.com/watch?v=wQQR60KtnFY) *(EN)* — *صياغة الملخصات التنفيذية والتوصيات الواضحة للإدارة.*
- [ProgrammingKnowledge — Learn Microsoft Power BI in One Video](https://www.youtube.com/watch?v=4igq44jaWS8) *(EN)* — *تقديم اللوحات والمؤشرات بصورة تدعم القرار السريع.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

تقيّم الأداة مسودات المذكرات التنفيذية على مقياس من `100` نقطة عبر 6 محاور (BLUF، الأثر، الشفافية، المسؤول والموعد، نزاهة المحور الصفري، وتقليص الحشو التقني)، وتقارن مسودة ضعيفة بنسخة جاهزة لمجلس الإدارة.

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جداول التحليل والقرار.
2. شغّل أداة التدقيق والنمذجة البرمجية محلياً:
   ```bash
   python3 examples/executive_memo_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تحويل مسودة تحليل معقدة إلى مذكرة تنفيذية من `100/100` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] الالتزام بقائمة التحقق ذات البنود الستة قبل مشاركة أي تحليل مع أصحاب المصلحة.
- [ ] تحديد المالك والموعد النهائي والمدى الثقي بوضوح دون مبالغة أو تضليل بصري.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/executive_memo_auditor.py`](examples/executive_memo_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-decision-frameworks/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-analytics-product/README.md)
