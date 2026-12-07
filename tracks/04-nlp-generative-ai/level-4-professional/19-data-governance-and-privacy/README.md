[⬅️ المحطة السابقة](../18-benchmarking-and-red-teaming/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-production-genai-application/README.md)

---

# المحطة 19 — `Data governance and privacy` | حوكمة البيانات والخصوصية

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تحليل حالة + تدقيق آلي) |
| **المتطلب السابق** | [المحطة 18 — القياس المعياري واختبار الاختراق](../18-benchmarking-and-red-teaming/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/privacy_governance_auditor.py`](examples/privacy_governance_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في تطبيقات الذكاء التوليدي، لا تنتهي مخاطر البيانات عند جودة الإجابة؛ لأن إرسال بيانات العملاء الشخصية (`PII`) إلى نموذج خارجي دون ضوابط، أو حفظ المطالبات (`Prompts`) الخام في ملفات السجلات لمدة غير محدودة، يمثّل خرقاً تنظيمياً وأمنياً مباشراً.
تجمع هذه المحطة بين **حوكمة البيانات والامتثال لنظام حماية البيانات الشخصية (`PDPL`)** وبين الأتمتة الهندسية: تنقيح الهوية الوطنية والجوال والآيبان والأسرار تلقائياً، إخفاء هوية المستخدم (`Pseudonymization`)، والتحقق البرمجي من سياسات الاحتفاظ ومنع التدريب قبل السماح بالإطلاق.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصنيف البيانات الحساسة في تطبيقات اللغة (`Saudi National ID`، `Phone`، `Email`، `IBAN`، `API Keys`) وتنقيحها قبل التسجيل.
2. التمييز بين **التنقيح (`Redaction`)** وبين **الترميز المستعار (`Pseudonymization`)** لحساب الإحصائيات دون كشف الهوية.
3. تطبيق بوابة تدقيق حوكمة تتحقق آلياً من مدة الاحتفاظ (`<= 30` يوماً)، التشفير، ومنع تدريب المزوّد الخارجي على بيانات المستخدمين.
4. استكمال ورقة عمل دراسة الحالة وصياغة قرار إطلاق موثق متوافق مع ضوابط `PDPL`.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار حماية البيانات وبوابة الامتثال قبل الإطلاق (`PDPL Governance Gate`)

```mermaid
flowchart LR
    IN["Raw User Prompt + ID"] --> RED["1. PII Redaction<br/>(ID · Phone · Email · IBAN · Secret)"]
    RED --> PSD["2. SHA-256 Pseudonymization<br/>(user_hash)"]
    PSD --> LOG["Clean Telemetry Log (<= 30d)"]
    CFG["Deployment Governance Config"] --> AUD{"3. Compliance Audit<br/>Retention · Opt-Out · Encryption · Region"}
    AUD -- "Violations > 0" --> BLK["BLOCKED"]
    AUD -- "0 Violations" --> APP["APPROVED"]
```

### لماذا يختلف `LLM Logging` عن سجلات الأنظمة التقليدية؟
في البرمجيات التقليدية تسجّل السجلات أرقام طلبات ومعرفات قصيرة؛ أما في تطبيقات `GenAI` فغالباً ما يسجّل المطورون **كامل نص المطالبة (`Prompt`) والإجابة** مما يحوّل ملفات `JSONL` إلى قاعدة بيانات غير مشفرة لأسرار العملاء!

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حفظ نص المحادثات الخام لتصحيح الأخطاء دون تنقيح مسبق | تسرب بيانات الموظفين والعملاء عند فحص السجلات أو اختراقها | تمرير جميع السجلات عبر `redact_and_pseudonymize()` إلزامياً قبل الكتابة |
| استخدام واجهة سحابية عامة بدون تعطيل التدريب على البيانات | قد تدخل معلومات داخلية سرية ضمن بيانات تدريب مستقبلية | تفعيل عقد `Zero-Data-Retention / Opt-out` أو استضافة محلية داخل النطاق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — تطبيق معارف معالجة اللغة في بناء أنظمة إنتاجية قابلة للتوسع وآمنة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تأمين تطبيقات الذكاء التوليدي وتشغيلها وحوكمتها في بيئة الإنتاج.

### ب) مصادر إضافية مختارة
- [SDAIA — Personal Data Protection Law (PDPL) & AI Ethics](https://sdaia.gov.sa/) — المرجع الوطني الرسمي لنظام حماية البيانات الشخصية ومبادئ أخلاقيات الذكاء الاصطناعي.
- [OWASP — Sensitive Information Disclosure in LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) — تحليل مخاطر كشف البيانات الحساسة في تطبيقات النماذج اللغوية وضوابط الحماية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *حوكمة البيانات وحماية الخصوصية في أنظمة الذكاء التوليدي.*
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *ضوابط الأمان وحماية الأسرار ومنع تسريب البيانات.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل حقول التشخيص ومصفوفة الضوابط وتوقيع الإطلاق.
2. شغّل مدقق الخصوصية والحوكمة البرمجي لمقارنة النسخة غير المطابقة (`v1.0`) بالنسخة المطابقة (`v1.1`):
   ```bash
   python3 examples/privacy_governance_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إكمال ورقة الحوكمة وإضافة فحص تصنيف السرية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من تنقيح جميع أنواع البيانات الشخصية (`PII`) الخمسة قبل كتابة أي سجل.
- [ ] استيعاب شروط التوافق الأربعة في بوابة `PDPL` (`Redaction`، `Retention <= 30d`، `Opt-out`، `Encryption/Region`).
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/privacy_governance_auditor.py`](examples/privacy_governance_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-benchmarking-and-red-teaming/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-production-genai-application/README.md)
