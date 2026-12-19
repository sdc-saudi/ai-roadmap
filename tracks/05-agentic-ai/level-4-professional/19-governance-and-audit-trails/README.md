[⬅️ المحطة السابقة](../18-observability-and-incident-handling/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-agent-product/README.md)

---

# المحطة 19 — `Governance and audit trails` | الحوكمة وسجلات التدقيق (Audit Trails)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + دراسة حالة + تنفيذ أداة التدقيق) |
| **المتطلب السابق** | [المحطة 18 — المراقبة والتعامل مع الحوادث](../18-observability-and-incident-handling/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في القطاعات المنظمة مثل المال والصحة والخدمات الحكومية، لا يكفي أن يعمل الوكيل بدقة؛ بل يجب أن يثبت للجهات الرقابية **من قرر ماذا، ومتى، وتحت أي موافقة، مع ضمان عدم تلاعب أي طرف بالسجل بعد وقوعه**.
تجمع هذه المحطة بين **حوكمة الإطلاق المؤسسي (`Governance Sign-off`)** وبناء **سجل تدقيق متسلسل التجزئة (`SHA-256 Hash-Chained Audit Ledger`)** منقّح تلقائياً من البيانات الشخصية (`PII Redaction`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم سجل تدقيق غير قابل للتلاعب يربط كل قيد ببصمة القيد السابق (`prev_hash -> entry_hash`) عبر `SHA-256`.
2. تنقيح البيانات الشخصية والأسرار تلقائياً (`Email`، `Saudi Phone`، `API Keys`) قبل كتابة أي سطر في سجل التدقيق.
3. التحقق الرياضي من سلامة السلسلة (`verify_integrity()`) وكشف أي تعديل لاحق في المحتوى أو الترتيب.
4. إعداد مصفوفة اعتماد الحوكمة قبل إطلاق الوكلاء في بيئة مؤسسية.

---

## 3. الشرح المفاهيمي والتقني المركز

### بنية سلسلة التدقيق المشفرة بخوارزمية `SHA-256` وتنقيح `PII`

```mermaid
flowchart LR
    EV["Agent / HITL Event"] --> PII["1. PII & Secret Redaction"]
    PII --> HASH["2. SHA-256(seq + actor + action + summary + prev_hash)"]
    HASH --> LED["3. Append-Only Ledger"]
    LED --> VER{"verify_integrity()"}
    VER -- "Match" --> OK["Immutable Chain Verified"]
    VER -- "Mismatch" --> TAM["Tampering Detected at seq=K"]
```

### ضوابط حوكمة الوكلاء وسجلات التدقيق

| الضابط | الآلية التنفيذية | ما الذي يثبته للتدقيق؟ |
| :--- | :--- | :--- |
| **تنقيح الخصوصية (`PII`)** | استبدال الإيميل والجوال والمفاتيح قبل التخزين | الامتثال لسياسات حماية البيانات (`PDPL`) |
| **ربط `SHA-256`** | تضمين `prev_hash` في حساب بصمة القيد التالي | انكشاف أي حذف أو تعديل لاحق فوراً |
| **ربط هوية المراجع** | تسجيل `actor` وموافقة `HITL` داخل السلسلة | المساءلة الواضحة للقرارات الحساسة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حفظ سجل التدقيق في ملف نصي عادي دون بصمة تسلسلية | يمكن تعديل سطر أو حذف موافقة دون أي أثر | ربط كل قيد ببصمة القيد السابق في سلسلة `SHA-256` قابلة للفحص |
| حفظ حمولات الأدوات الخام بما تحويه من هوية أو مفتاح API في السجلات | تحويل سجل التدقيق نفسه إلى ثغرة تسريب بيانات | تشغيل `redact_pii()` كإلزام قبل حساب البصمة والكتابة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [NIST AI Resource Center (AIRC) — AI RMF](https://airc.nist.gov/) — الإطار القياسي لإدارة مخاطر الذكاء الاصطناعي (Govern, Map, Measure, Manage).
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — حوكمة الوكلاء وسجلات التدقيق غير القابلة للتلاعب والامتثال.

### ب) مصادر إضافية مختارة
- [NIST AI Resource Center (AIRC) — AI RMF](https://airc.nist.gov/) — الإطار القياسي لإدارة مخاطر الذكاء الاصطناعي (Govern, Map, Measure, Manage).
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني الرسمي للذكاء الاصطناعي والحوكمة في المملكة العربية السعودية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *توثيق سجلات التدقيق وحوكمة قرارات الوكلاء المؤسسية.*
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *مخاطر حقن الأوامر وحماية تطبيقات النماذج اللغوية.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

تشمل المحطة دراسة حالة تطبيقية في [`worksheet.md`](worksheet.md) ومحرك سجل تدقيق متسلسل التجزئة بخوارزمية `SHA-256` مع تنقيح تلقائي لبيانات `PII` وكشف التلاعب.

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل بنود التحليل والتدقيق.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/audit_trail_governor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تنقيح رقم الهوية الوطنية والتحقق من كشف حذف سجل من منتصف السلسلة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلية كشف التلاعب في السلاسل المترابطة بخوارزمية `SHA-256`.
- [ ] تطبيق تنقيح PII قبل تخزين أي حدث تدقيق.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/audit_trail_governor.py`](examples/audit_trail_governor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-observability-and-incident-handling/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-end-to-end-agent-product/README.md)
