[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `A/B testing and KPI analysis` | تحليل اختبارات A/B ومؤشرات الأداء

> **المسار:** علم البيانات والتحليل (`Data Science & Analytics`) · **المستوى:** المتوسط (`Intermediate`)  
> **الشهادة المقترحة بعد الإنجاز:** [Google Data Analytics Professional Certificate](https://www.coursera.org/professional-certificates/google-data-analytics) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

أطلق فريق المنتج تجربة لتحسين مسار الدفع (`Guided Checkout`) مقابل المسار الحالي (`Control`)، وتحتاج القيادة إلى قرار واضح: **هل نطلق الميزة أم نوقفها؟**  
يدمج هذا المشروع مهارات المستوى الثاني: تصميم لوحة KPI ومؤشرات وقائية، التحقق من صحة التوزيع عبر **`SRM`**، حساب الدلالة الإحصائية (`Z-Test` + `95% CI` + `Bootstrap`)، وتلخيص التوصية وفق إطار **`SCQA`** داخل مشروع قابل للتكرار.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    DATA["Experiment Assignment & Orders"] --> SRM{"1. SRM Gate<br/>(Chi-Square p >= 0.001)"}
    SRM -- "Fail" --> STOP["Halt & Fix Instrumentation"]
    SRM -- "Pass" --> INF["2. Two-Prop Z-Test + Bootstrap CI"]
    INF --> GRD["3. Guardrail Check (Refunds <= 4%)"]
    GRD --> MEMO["4. BI Scorecard + SCQA Recommendation"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **بوابة الثقة بالتجربة:** التحقق من القوة الإحصائية واختبار `SRM` تلقائياً قبل أي حساب للنتائج.
2. **الاستدلال متعدد المقاييس:** حساب الأثر على نسبة التحويل (`Z-Test` + `95% CI`) وعلى قيمة الطلب (`Bootstrap CI`) مع اختبار الشرائح بتصحيح `Holm-Bonferroni`.
3. **تقييم المؤشرات الوقائية:** التحقق من بقاء معدل الاسترجاع (`Refund Rate`) وزمن الاستجابة ضمن السقف المسموح.
4. **التقرير التنفيذي القابل للتكرار:** إصدار توصية `SHIP / HOLD` بصيغة `SCQA` مدفوعة بإعدادات JSON ثابتة.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية نظيفة وقابلة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وخطوات التطوير.
- [`starter/ab_kpi_analyzer.py`](starter/ab_kpi_analyzer.py) — نواة تحليل اختبارات A/B مع بوابة SRM، اختبار Z، فترات ثقة Bootstrap، ومخرجات SCQA التنفيذية.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **تصميم التجربة وفحص SRM** | 25% | حساب حجم العينة، التحقق من التوزيع المتوازن، ورفض أي عينة مختلة |
| **الاستدلال الإحصائي وفترات الثقة** | 30% | تطبيق `Z-Test` / `Welch` / `Bootstrap` + تصحيح الشرائح |
| **تقييم مؤشرات الأداء (`KPI`) والمؤشرات الوقائية (`Guardrails`)** | 25% | ربط التجربة بمؤشر النجم القطبي (`North Star`) والمؤشرات الوقائية |
| **السرد التنفيذي SCQA وقابلية التكرار** | 20% | تقرير واضح البنية يبدأ بالقرار + اختبارات آلية نظيفة |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على مستودع GitHub منظّم مع `README` احترافي ونتائج ومخرجات قابلة لإعادة الإنتاج.
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتقدم](../../level-3-advanced/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)
