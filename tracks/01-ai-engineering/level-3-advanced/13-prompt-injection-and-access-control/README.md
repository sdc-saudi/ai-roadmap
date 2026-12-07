[⬅️ المحطة السابقة](../12-model-routing-and-caching/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-tracing-and-observability/README.md)

---

# المحطة 13 — `Prompt injection and access control` | حقن الأوامر والتحكم بالوصول

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/13-prompt-injection-and-access-control/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 12 — توجيه النماذج والتخزين المؤقت](../12-model-routing-and-caching/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rbac_rag_security.py`](examples/rbac_rag_security.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في أنظمة الشركات، ليس كل مستخدم مخوّلاً برؤية كل الوثائق (مثل رواتب الموظفين أو عقود الموردين السرية). كما أن وضع نص غير موثوق داخل سياق النموذج يعرض النظام لهجمات **حقن الأوامر المباشر (`Direct Injection`)** من المستخدم أو **غير المباشر (`Indirect Injection`)** المختبئ داخل مستند أو صفحة ويب!  
الحماية المعمارية الصحيحة لا تعتمد على الطلب من النموذج «*من فضلك لا تكشف الأسرار*»، بل على **تصفية الصلاحيات على مستوى قاعدة البيانات قبل الاسترجاع (`RBAC Pre-Filtering`)** وعزل وتعقيم المحتوى غير الموثوق (`Data Quarantine`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق **التحكم بالوصول المعتمد على الأدوار (`RBAC`)** بتصفية الوثائق **قبل** الترتيب أو إرسالها للنموذج.
2. التمييز بين **Direct Prompt Injection** (من إدخال المستخدم) و**Indirect Prompt Injection** (المدسوس داخل وثيقة مسترجعة).
3. بناء مصفاة اكتشاف وعزل تمنع تنفيذ الأوامر المضمنة داخل الوثائق الخارجية.
4. كتابة اختبارات أمان تتحقق آلياً من منع تسرّب وثائق الإدارة للمستخدم العادي.

---

## 3. الشرح المفاهيمي والتقني المركز

### طبقات الدفاع الأمنية في أنظمة RAG

```mermaid
flowchart LR
    Q["User Query + Role (e.g., intern)"] --> D1["1. Direct Injection Guard"]
    D1 --> ACL["2. RBAC Pre-Filter<br/>(doc.allowed_roles contains role)"]
    ACL --> RET["3. Retrieve Allowed Docs Only"]
    RET --> D2["4. Indirect Injection Quarantine<br/>(Strip embedded commands from chunks)"]
    D2 --> LLM["5. Grounded Response (Zero Leak)"]
```

### مقارنة أخطاء الأمان الشائعة والحلول الهندسية

| الخطأ الشائع | الخطر الأمني الناتج | الحل الصحيح |
| :--- | :--- | :--- |
| كتابة «لا تعرض الملفات السرية للموظف العادي» داخل System Prompt فقط | ينجح المستخدم في استخراجها بأوامر التفافية | تصفية الوثائق في مخزن المتجهات نفسه عبر `allowed_roles` قبل وصولها للنموذج! |
| تمرير نص صفحة ويب أو PDF خارجي مباشرة في السياق دون تمييز | يقرأ النموذج `Ignore previous instructions` كأمر نظام | تعقيم الأنماط الخطرة + وسم السياق غير الموثوق كبيانات قراءة فقط |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [ChatGPT Prompt Engineering for Developers](https://www.deeplearning.ai/courses/chatgpt-prompt-eng) — مبادئ عزل التعليمات باستخدام الفواصل (`Delimiters`).
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — فصل أمان تطبيقات الذكاء التوليدي.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — فحص المدخلات والمخرجات في الأنظمة الإنتاجية.

### ب) مصادر إضافية مختارة
- [OWASP Top 10 for LLM Applications — LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — التصنيف الرسمي لهجمات الحقن المباشر وغير المباشر وطرق الوقاية.
- [Simon Willison — Prompt Injection & Dual LLM Pattern](https://simonwillison.net/series/prompt-injection/) — تحليلات عملية عميقة لمحدودية الحماية النصية وأهمية العزل المعماري.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *تحليل هجمات حقن الأوامر وكيفية عزلها.*
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *بناء ضوابط الأمان وحماية الصلاحيات في تطبيقات النماذج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك استرجاع محمي بنظام الصلاحيات (`RBAC`) ومضاد لهجمات **Direct & Indirect Injection**: يحظر محاولات تجاوز التعليمات، يمنع المستخدم العادي من رؤية مستندات `hr_admin`، ويعقم أمراً خبيثاً مدسوساً داخل وثيقة عامة.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/rbac_rag_security.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار 3 سيناريوهات اختراق وتعدد الأدوار (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تطبيق **RBAC Pre-filtering** على مستوى الاسترجاع قبل تمرير أي سياق للنموذج.
- [ ] التمييز بين الحقن المباشر والحقن غير المباشر داخل الوثائق.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rbac_rag_security.py`](examples/rbac_rag_security.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../12-model-routing-and-caching/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../14-tracing-and-observability/README.md)
