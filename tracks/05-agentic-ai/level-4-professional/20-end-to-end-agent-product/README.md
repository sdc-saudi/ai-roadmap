[⬅️ المحطة السابقة](../19-governance-and-audit-trails/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-governed-production-agent-audit-logs/README.md)

---

# المحطة 20 — `End-to-end agent product` | منتج وكيل ذكي متكامل

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/20-end-to-end-agent-product/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — الحوكمة وسجلات التدقيق](../19-governance-and-audit-trails/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في المحطة الختامية للمسار، نجمع جميع المكونات الهندسية في **منتج وكيل ذكي متكامل وجاهز للإنتاج**: يقرأ الطلبات بأسلوب `MCP`، يطهر النصوص الخارجية من حقن الأوامر، يفرض صلاحيات `RBAC`، يوقف العمليات الحساسة عند بوابة `HITL`، يراقب سقف الرموز، ويوثق كل خطوة في سجل تدقيق `SHA-256` غير قابل للتلاعب.
يمثل هذا التصميم القالب المرجعي الذي ينطلق منه المهندس لبناء منتجات الوكلاء في بيئات العمل الحقيقية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. توحيد الطبقات الست في خط تشغيل واحد: `Sanitizer -> Budget -> Router -> RBAC -> HITL -> AuditLedger`.
2. ضمان تمرير كل استثناء أو رفض أمني (`SECURITY_BLOCK` و`RBAC_DENIED`) إلى سجل التدقيق المشفر.
3. تنفيذ سيناريو متكامل يجمع القراءة العادية، تحييد الحقن غير المباشر، رفض الصلاحية، والموافقة البشرية.
4. التحقق الرياضي من سلامة سلسلة التدقيق بعد اكتمال دورة حياة المنتج.

---

## 3. الشرح المفاهيمي والتقني المركز

### المعمارية المرجعية لمنتج الوكيل الذكي المتكامل

```mermaid
flowchart LR
    IN["User Request + External Note"] --> SAN["1. Injection Sanitizer"]
    SAN --> BUD["2. Token & Cost Budget"]
    BUD --> RBAC{"3. RBAC & Tool Contract"}
    RBAC -- "Denied" --> AUD["SHA-256 Audit Ledger"]
    RBAC -- "Allowed" --> HITL{"4. HITL Risk Gate"}
    HITL -- "LOW" --> EXEC["5. Execute Tool"]
    HITL -- "HIGH" --> PAUSE["Pause & Resume on Approval"]
    PAUSE --> EXEC
    EXEC --> AUD
```

### تكامل محطات المسار داخل المنتج النهائي

| الطبقة في المنتج | المحطة المقابلة في المسار | وظيفتها الحيوية |
| :--- | :--- | :--- |
| **`Sanitizer & Firewall`** | المحطتان `14` و`17` | تحييد حقن الأوامر وعزل الصلاحيات |
| **`Budget & Orchestrator`** | المحطتان `15` و`16` | ضبط الرموز وحماية الاعتمادية |
| **`HITL & AuditLedger`** | المحطتان `09` و`19` | الموافقات البشرية وسلسلة التدقيق `SHA-256` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تسجيل العمليات الناجحة فقط في سجل التدقيق وإغفال محاولات الرفض والحقن | تختفي إشارات الهجوم ومحاولات تجاوز الصلاحية | تسجيل كل حدث (`SECURITY_BLOCK`، `RBAC_DENIED`، `HITL_PAUSED`، `EXECUTED`) |
| تعقيد المنتج قبل وجود اختبار شامل يربط الطبقات من البداية للنهاية | تعارض بين فحص الأمان وتنفيذ الأداة يظهر متأخراً | كتابة اختبار مسار كامل (`End-to-End Flow`) يتحقق من التفاعل والتسلسل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — الجمع المعماري بين التصميم الوكيل والضوابط الإنتاجية في منتج متكامل.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيق دورة التطوير الكاملة للأنظمة الوكيلة الموثوقة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — النظرة الشمولية لبناء أنظمة وكيلة بسيطة وموثوقة وقابلة للتوسع.
- [Model Context Protocol — Specification](https://modelcontextprotocol.io/specification) — دمج واجهة الأدوات والموارد القياسية في المنتج النهائي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — *بناء منتج وكيل ذكي يجمع الاسترجاع وMCP والمراقبة.*
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — *نشر خدمة وكلاء متكاملة مع الاختبارات والضوابط.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل المثال منتجاً متكاملاً يمر بأربع حالات متتابعة (قراءة مع نص ملغوم، محاولة استرداد غير مخولة، تعليق استرداد مشغل، ثم اعتماده) ويتحقق من سلامة 6 قيود في سجل التدقيق.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/end_to_end_agent_product.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة حالة رفض HITL ومقارنة أثر تلاعب في سلسلة التدقيق (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] ربط طبقات الأمان والميزانية والموافقة البشرية (`HITL`) والتدقيق في منتج واحد متماسك.
- [ ] تسجيل جميع أحداث السماح والرفض في سلسلة `SHA-256`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/end_to_end_agent_product.py`](examples/end_to_end_agent_product.py) وإتمام [`assignment.md`](assignment.md)، ثم الانتقال إلى [**مشروع المستوى المحترف**](../project-governed-production-agent-audit-logs/README.md).

---

[⬅️ المحطة السابقة](../19-governance-and-audit-trails/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-governed-production-agent-audit-logs/README.md)
