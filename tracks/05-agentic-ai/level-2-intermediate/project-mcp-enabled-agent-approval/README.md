[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)

---

# مشروع المستوى المتوسط — `MCP-enabled agent with approval step` | وكيل يدعم MCP مع خطوة موافقة بشرية

> **المسار:** الوكلاء الأذكياء (`Agentic AI`) · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الشهادة المقترحة بعد الإنجاز:** [GitHub Copilot (GH-300)](https://learn.microsoft.com/en-us/credentials/certifications/github-copilot/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

في فرق العمليات السحابية، يحتاج الوكيل لقراءة حالة الخدمات عبر بروتوكول موحد (`MCP`)، لكن لا يجوز له تنفيذ إجراءات حساسة مثل إعادة تشغيل خدمة إنتاجية إلا بعد موافقة مسؤول المناوبة.
يجمع هذا المشروع محطات المستوى المتوسط في **وكيل متصل بخادم MCP** يكتشف الأدوات عبر `tools/list`، يقرأ سياسات التشغيل عبر `resources/read`، ويمرر العمليات الخطرة عبر **بوابة موافقة بشرية (`HITL`)** قبل التنفيذ.

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    U["Operator Request"] --> AG["MCPApprovalAgent"]
    AG -->|"initialize / tools/list / resources/read"| MCP["MockMCPServer"]
    AG --> GATE{"Tool Risk?"}
    GATE -- "LOW (Read)" --> EXEC["tools/call Immediately"]
    GATE -- "HIGH (Write/Restart)" --> PAUSE["Pause at PendingApproval"]
    PAUSE -- "Approved" --> EXEC
    PAUSE -- "Rejected" --> ABORT["Safe Reject + Audit History"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **تكامل بروتوكول MCP:** تنفيذ التهيئة `initialize` واكتشاف الأدوات `tools/list` وقراءة الموارد `resources/read` واستدعاء الأدوات `tools/call`.
2. **بوابة الموافقة البشرية HITL:** تعليق العمليات عالية المخاطر وإصدار `approval_id` قبل التنفيذ مع دعم القبول والرفض.
3. **سياق الذاكرة والتشغيل:** استرجاع نص السياسة من مورد `MCP` وإرفاقه بسجل القرار والتدقيق.
4. **حالات اختبار حتمية:** اختبار مسار القراءة الفورية، مسار القبول بعد الإيقاف، ومسار الرفض الآمن.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة انطلاق عملية جاهزة للتشغيل والتطوير:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع.
- [`starter/mcp_hitl_agent.py`](starter/mcp_hitl_agent.py) — نواة المشروع القابلة للتشغيل والاختبار المحلي.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **تنفيذ دورة MCP واكتشاف الأدوات والموارد** | 30% | التزام كامل بعقود `initialize`، `tools/list`، `resources/read`، `tools/call` |
| **تصنيف المخاطر وبوابة HITL** | 30% | تعليق العمليات الحرجة واستئنافها أو رفضها بدقة |
| **الاختبارات الحتمية ومعالجة الحالات الحدية** | 20% | تغطية فشل المعاملات ورفض الاعتماد وتكرار القرار |
| **جودة التوثيق والتشغيل السريع** | 20% | وضوح التشغيل المحلي بدون اعتماديات خارجية |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على مستودع GitHub خاص مع `README` احترافي وأمثلة مدخلات ومخرجات التشغيل.
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى التالي](../../level-3-advanced/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتوسط](../README.md) · [المستوى التالي ➡️](../../level-3-advanced/README.md)
