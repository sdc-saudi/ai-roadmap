[⬅️ المحطة السابقة](../06-planning-and-orchestration/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-memory-and-retrieval/README.md)

---

# المحطة 07 — `MCP concepts and servers` | مفاهيم وخوادم بروتوكول MCP

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/07-mcp-concepts-and-servers/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 06 — التخطيط والتنسيق](../06-planning-and-orchestration/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/mcp_jsonrpc_server.py`](examples/mcp_jsonrpc_server.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

مع تزايد الأدوات ومصادر البيانات، يصبح ربط كل وكيل بكل أداة بشكل مخصص عبئاً هندسياً (`M×N Integration Problem`).
يقدّم **بروتوكول سياق النموذج (`MCP — Model Context Protocol`)** واجهة موحدة عبر **`JSON-RPC 2.0`** تفصل بوضوح بين **الأدوات (`Tools` — أفعال يتحكم بها النموذج)** و**الموارد (`Resources` — سياق للقراءة يديره التطبيق)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم دورة حياة خادم `MCP`: التفاوض (`initialize`)، والاكتشاف (`tools/list` و`resources/list`)، والتنفيذ (`tools/call` و`resources/read`).
2. بناء خادم وعميل `MCP` كاملين فوق `JSON-RPC 2.0` بمكتبات Python القياسية.
3. التمييز العملي بين `Tools` (أفعال ذات معاملات) و`Resources` (معرفات `URI` للقراءة).
4. تطبيق رموز خطأ JSON-RPC القياسية (`-32700`، `-32601`، `-32602`، `-32002`).

---

## 3. الشرح المفاهيمي والتقني المركز

### تدفق رسائل JSON-RPC 2.0 في خادم MCP

```mermaid
sequenceDiagram
    participant C as MCP Client (Agent Host)
    participant S as MCP Server
    C->>S: initialize (protocolVersion, capabilities)
    S-->>C: capabilities (tools, resources)
    C->>S: tools/list
    S-->>C: [query_service_health + inputSchema]
    C->>S: resources/read (uri="docs://runbooks/...")
    S-->>C: contents (text/markdown)
    C->>S: tools/call (name, arguments)
    S-->>C: content + isError=false
```

### الفرق الجوهري بين الموارد (Resources) والأدوات (Tools) في MCP

| العنصر | `Resources` (الموارد) | `Tools` (الأدوات) |
| :--- | :--- | :--- |
| **الدور المفاهيمي** | الأسماء والبيانات السياقية (`Nouns`) | الأفعال والعمليات القابلة للتنفيذ (`Verbs`) |
| **جهة التحكم** | التطبيق المضيف / المستخدم (`Application-Controlled`) | النموذج / الوكيل (`Model-Controlled`) |
| **المعرف القياسي** | معرف `URI` مثل `docs://runbooks/...` | اسم فريد + `inputSchema` بصيغة JSON Schema |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| السماح بتنفيذ `tools/call` قبل إتمام مصافحة `initialize` | تباين في إصدارات البروتوكول وتجاهل قدرات العميل | رفض الطلبات قبل `initialize` برمز `-32002` |
| الخلط بين `Resource` للقراءة و`Tool` لتنفيذ إجراء له أثر جانبي | يجلب النموذج ملفات حساسة عشوائياً أو يعامل القراءة ككتابة | فصل البيانات السياقية الثابتة في `resources/read` والعمليات في `tools/call` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — أساسيات ربط الوكلاء بمصادر البيانات والأدوات عبر بروتوكولات موحدة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم خدمات الذكاء الاصطناعي القابلة للتوسع وفصل الأدوات عن النموذج.

### ب) مصادر إضافية مختارة
- [Model Context Protocol — Specification](https://modelcontextprotocol.io/specification) — المواصفة الرسمية لبروتوكول MCP وأدوار Tools وResources.
- [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification) — المرجع الرسمي لهيكل رسائل JSON-RPC وأكواد الأخطاء.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What is MCP? Integrate Agents with APIs](https://www.youtube.com/watch?v=eur8dUO9mvE) *(EN)* — *مقدمة مرئية لبروتوكول Model Context Protocol وربطه بالأنظمة.*
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — *دورة تطبيقية لبناء خوادم وعملاء MCP بلغة Python.*
- [Elastic — How Model Context Protocol Works with RAG](https://www.youtube.com/watch?v=twlL3szE38s) *(EN)* — *تكامل بروتوكول MCP مع استرجاع البيانات والمستندات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال خادم وعميل `MCP` كاملين يدعمان `initialize` و`tools/list` و`tools/call` و`resources/list` و`resources/read` مع اختبار فشل ما قبل التهيئة والأساليب غير الموجودة.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/mcp_jsonrpc_server.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة أداة ثانية ومورد جديد إلى خادم MCP والتحقق من قائمة الاكتشاف (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تطبيق دورة حياة `MCP` كاملة عبر `JSON-RPC 2.0`.
- [ ] التمييز الدقيق بين `Resources` و`Tools`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/mcp_jsonrpc_server.py`](examples/mcp_jsonrpc_server.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../06-planning-and-orchestration/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../08-memory-and-retrieval/README.md)
