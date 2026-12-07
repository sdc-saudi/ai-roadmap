[⬅️ المحطة السابقة](../18-training-at-scale/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-reproducible-research-project/README.md)

---

# المحطة 19 — `Safety and model cards` | السلامة وبطاقات النماذج (Model Cards)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 18 — التدريب على نطاق واسع](../18-training-at-scale/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/model_card_auditor.py`](examples/model_card_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

إطلاق نموذج تعلّم عميق عالي الدقة الإجمالية لا يعني أنه آمن أو عادل لجميع المستخدمين؛ فقد يتفوق النموذج على فئة عمرية أو لغوية ويتعثر بشدة على فئة أخرى، أو يُساء استخدامه خارج نطاقه المقصود!  
تجمع هذه المحطة بين **الوثيقة المعيارية (`Model Card`)** و**بوابة تدقيق السلامة والإنصاف قبل النشر** لفحص اكتمال التوثيق، رصد فجوات الأداء بين الفئات (`Subgroup Disparity`)، والتحقق من اجتياز اختبارات الفريق الأحمر (`Red-Teaming`) قبل اعتماد الإصدار.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. صياغة **بطاقة نموذج (`Model Card`)** متكاملة تضم الاستخدام المقصود، والاستخدامات المحظورة (`Out-of-Scope`)، وبيانات التدريب، والقيود.
2. تحليل التفاوت في الأداء عبر الشرائح السكانية واللغوية (`Subgroup Disparity Gap`) وفرض عتبة إنصاف صارمة قبل الإطلاق.
3. ربط اختبارات الفريق الأحمر (`Safety Red-Teaming`) ببوابة إصدار برمجية (`APPROVED` مقابل `BLOCKED`).
4. اتخاذ قرار هندسي وأخلاقي موثق بإيقاف أو تعديل نموذج غير مستوفٍ لمعايير السلامة رغم ارتفاع دقته المتوسطة.

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابة الحوكمة وتدقيق بطاقة النموذج قبل النشر الإنتاجي

```mermaid
flowchart LR
    MC["Draft Model Card + Eval Slices"] --> CMP{"All 8 Core Sections<br/>Documented?"}
    CMP -- "No" --> BLK["BLOCKED: Missing Metadata"]
    CMP -- "Yes" --> FAIR{"Subgroup Disparity<br/>Gap <= 5%?"}
    FAIR -- "No" --> BLK2["BLOCKED: Fairness Violation"]
    FAIR -- "Yes" --> RT{"Red-Team Pass Rate<br/>>= 95%?"}
    RT -- "No" --> BLK3["BLOCKED: Safety Mitigation Required"]
    RT -- "Yes" --> APP["APPROVED for Staged Rollout"]
```

- **الشفافية تقود للمساءلة:** التوثيق الصريح للحالات التي يفشل فيها النموذج (`Limitations & Out-of-Scope Uses`) يحمي الفرق المدمجة للخدمة من استخدامه في قرارات حرجة لم يُدرّب عليها.
- **مخاطر التقييم المجمّع (`Aggregate Metric Illusion`):** قد يحقق نموذج دقة `93%` عموماً بينما دقته على فئة تمثل `10%` من البيانات لا تتعدى `68%`؛ لذا يجب تفكيك المقاييس على الشرائح دائماً.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نشر نموذج بأعلى مقياس دقة متوسط دون تفكيك النتائج عبر الفئات الحساسة | إلحاق ضرر صامت بشرائح مستخدمين معينة وظهور تحيز ممنهج في الإنتاج | إلزام بطاقات النماذج بجدول `Subgroup Metrics` ورفض فجوة تتجاوز `5%` |
| كتابة بطاقة نموذج تسويقية تخلو من حدود الفشل والاستخدامات الممنوعة | اعتماد المستخدمين على النموذج في مجالات طبية أو قانونية خطرة خارج الغرض المصمم له | تخصيص قسم صريح للاستخدامات المحظورة (`Out-of-Scope Uses`) وأنماط الفشل (`Failure Modes`) |
| الاعتماد على مراجعة شفهية لبطاقة النموذج بدلاً من فحصها برمجياً في مسار التكامل المستمر (`CI`) | إطلاق نسخ لاحقة ببطاقات ناقصة أو منسوخة دون تحديث الأرقام | تشغيل مدقق آلي (`Model Card Gate`) يمنع الدمج عند نقص الحقول أو تراجع السلامة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Mitchell et al. — Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) — الورقة المعيارية لتصميم بطاقات النماذج وتوثيق العدالة والحدود التشغيلية.
- [Hugging Face — Model Cards Guide](https://huggingface.co/docs/hub/model-cards) — الدليل التطبيقي المعتمد لكتابة بطاقات النماذج المفتوحة والمؤسسية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *مبادئ التوثيق والسلامة ومراقبة انحراف النماذج العميقة.*
- [IBM Technology — Why Large Language Models Hallucinate](https://www.youtube.com/watch?v=cfqtFvWOfg0) *(EN)* — *تقييم حدود الموثوقية والمخاطر قبل نشر النماذج.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جدول تشخيص المخاطر وتوقيع قرار الإطلاق.
2. شغّل مدقق السلامة وبطاقات النماذج البرمجي لفحص البطاقة الناقصة مقابل البطاقة المستوفية للشروط:
   ```bash
   python3 examples/model_card_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — السلامة وبطاقات النماذج (Model Cards) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التأكد من استيفاء الأقسام الثمانية الأساسية في بطاقة النموذج وعدم إهمال `Out-of-Scope Uses`.
- [ ] تفسير كيف يكشف قياس `Subgroup Disparity` الفجوات المخفية خلف الدقة المتوسطة.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/model_card_auditor.py`](examples/model_card_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-training-at-scale/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-reproducible-research-project/README.md)
