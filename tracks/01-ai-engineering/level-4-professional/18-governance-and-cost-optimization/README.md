[⬅️ المحطة السابقة](../17-reliability-and-load-testing/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-production-evaluation-and-incident-response/README.md)

---

# المحطة 18 — `Governance and cost optimization` | الحوكمة وتحسين التكلفة

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + نمذجة مالية + ورقة قرار) |
| **المتطلب السابق** | [المحطة 17 — الاعتمادية واختبارات التحمل](../17-reliability-and-load-testing/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/finops_cost_model.py`](examples/finops_cost_model.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في الأنظمة الإنتاجية عالية الاستخدام، قد ترتفع فاتورة النماذج اللغوية خلال أسابيع من عشرات الدولارات إلى آلاف الدولارات شهرياً إذا لم تُضبط بحوكمة واضحة (**AI FinOps & Governance**).  
تجمع هذه المحطة بين **الجانب المالي** (حساب وفورات التخزين المؤقت، توجيه النماذج، وتقليص السياق دون المساس بالجودة) و**الحوكمة المؤسسية** (بوابات الموافقة، سياسات الاحتفاظ بالبيانات، وحدود الإنفاق التلقائية `Spend Caps`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. نمذجة التكلفة الشهرية الكلية (`TCO`) لنظام ذكاء اصطناعي حسب عدد الطلبات، متوسط رموز الإدخال/الإخراج، وسعر الفئة.
2. تقييم أربع رافعات عملية لخفض التكلفة (**Prompt Caching**، **Semantic Caching**، **Model Routing**، **Context Trimming**).
3. إعداد حزمة حوكمة قبل الإطلاق (`Pre-Release Governance Sign-off`: الصلاحيات، الخصوصية، حدود الإنفاق، وسياسة السجلات).
4. صياغة توصية مالية ومعمارية مكتوبة لأصحاب القرار بناءً على أرقام قابلة للتحقق.

---

## 3. الشرح المفاهيمي والتقني المركز

### رافعات AI FinOps الأربعة وتأثيرها المالي

```mermaid
flowchart LR
    BASE["Baseline Monthly Cost<br/>(All-Pro · Full History)"] --> L1["1. Semantic & Prompt Caching<br/>(-25% to -45% calls)"]
    L1 --> L2["2. Model Routing (Mini vs Pro)<br/>(-50% blended token cost)"]
    L2 --> L3["3. Context & Chunk Trimming<br/>(-30% input tokens)"]
    L3 --> OPT["Optimized Governed Budget<br/>(Saved 70%+ with SLO Intact)"]
```

### مصفوفة الحوكمة قبل الإطلاق (Governance Sign-off Matrix)

| المحور | الضابط المطلوب | المسؤول |
| :--- | :--- | :--- |
| **حدود الإنفاق (`Budgets`)** | تنبيه عند `75%` + إيقاف تلقائي أو التحويل إلى نموذج `Mini` عند `100%` | AI Engineering + FinOps |
| **حماية البيانات (`PDPL / PII`)** | تنقيح تلقائي قبل الإرسال/التسجيل + سياسة احتفاظ `30` يوماً | Security / Data Protection |
| **مراقبة الجودة (`Quality Gate`)** | عدم تفعيل أي خفض تكلفة يقلل `MRR` أو دقة الإجابة عن الحد المعتمد | AI Engineering Lead |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| خفض التكلفة بالانتقال العشوائي لنموذج أصغر في كل المهام | تراجع حاد في جودة الاستنتاج المعقد وزيادة تذمر المستخدمين | تطبيق `Model Routing` مع قياس جودة كل فئة على حدة |
| تشغيل خدمة مفتوحة بدون حد إنفاق يومي/شهري | هجوم أو خطأ برمجي (`Retry Loop`) يستنزف ميزانية الشهر في ساعة! | فرض `Hard Daily Spend Cap` وتنبيهات شذوذ الاستهلاك |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — إدارة النماذج والتكلفة والمسؤولية المؤسسية.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — المفاضلة بين الدقة والزمن والتكلفة في النماذج.

### ب) مصادر إضافية مختارة
- [FinOps Foundation — AI Cost & Governance Framework](https://www.finops.org/) — الممارسات القياسية لضبط تكاليف البنية السحابية والذكاء الاصطناعي.
- [SDAIA — AI Ethics & Governance Principles](https://sdaia.gov.sa/) — الإطار الوطني لحوكمة أنظمة الذكاء الاصطناعي والشفافية والمساءلة.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *خفض تكلفة الاستدلال واستهلاك الذاكرة دون فقدان الجودة.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *أطر الحوكمة ومتابعة التكلفة التشغيلية لنماذج الذكاء الاصطناعي.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جدول القرار المالي والحوكمة.
2. شغّل حاسبة كفاءة الإنفاق السحابي (`FinOps`) البرمجية لمقارنة السيناريو الأساسي مقابل السيناريو المحسّن:
   ```bash
   python3 examples/finops_cost_model.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب خطة خفض 70% من الفاتورة وحزمة الموافقات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] نمذجة تكلفة التشغيل الشهرية وحساب أثر الكاش والتوجيه وتقليص السياق بدقة.
- [ ] استيفاء بنود الحوكمة (حدود الإنفاق، سياسة الخصوصية، وبوابة الجودة) قبل النشر.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/finops_cost_model.py`](examples/finops_cost_model.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-reliability-and-load-testing/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-production-evaluation-and-incident-response/README.md)
