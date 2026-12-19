[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Multimodal RAG service with eval suite` | خدمة RAG متعددة الوسائط مع حزمة تقييم

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المستوى:** المتقدم (`Advanced`)  
> **الشهادة المقترحة بعد الإنجاز:** [Azure AI Apps and Agents Developer (AI-103)](https://learn.microsoft.com/en-us/credentials/certifications/azure-ai-apps-and-agents-developer-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

في المؤسسات الحديثة، تجمع قواعد المعرفة بين وثائق نصية، لقطات شاشة، وجداول PDF—وتخضع لصلاحيات مستخدمين مختلفة، وتتطلب سرعة وتكلفة منضبطة.  
يبني هذا المشروع **خدمة RAG متقدمة متعددة الوسائط (`Multimodal RAG Service`)** تدمج:
1. استيعاباً متعدّد الوسائط محمياً بفحص `Magic Bytes`.
2. استرجاعاً هجيناً (`Hybrid Search + RRF + Reranker`) محمياً بالتصفية المسبقة للصلاحيات (`RBAC Pre-Filtering`) ومضاداً لحقن الأوامر.
3. موجّه نماذج وكاش دلالياً معزولاً حسب الدور، مع تتبع كامل (`Tracing + p95`) وحزمة تقييم آلية (`Eval Suite`).

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    IN["Multimodal Upload + Query + Role"] --> SEC["Magic Bytes + Injection + RBAC Guard"]
    SEC --> CACHE{"Role-Scoped Semantic Cache"}
    CACHE -- "Hit" --> TRACE["Trace Span + Reply"]
    CACHE -- "Miss" --> RET["Hybrid BM25+Vector (RRF + Rerank)"]
    RET --> ROUTE["Router (Mini / Pro)"]
    ROUTE --> TRACE
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **الاسترجاع والأمان:** عزل الصلاحيات (`RBAC`) قبل الترتيب، وتعقيم الحقن غير المباشر، والتحقق من الملفات بفحص `Magic Bytes`.
2. **الأداء والتكلفة:** دمج `Hybrid + RRF` مع `Router + Scoped Semantic Cache`.
3. **المراقبة والحزمة التقييمية:** تسجيل `Spans` منقحة من PII وحساب `MRR` و`Hit@K` و`Abstention` و`Security Leak Rate = 0%`.
4. **التشغيل والاختبارات:** ملف `README.md` واضح ونواة قابلة للتشغيل والاختبار التلقائي.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية جاهزة للتطوير:
- [`starter/README.md`](starter/README.md) — خطوات التشغيل والتوسيع.
- [`starter/service.py`](starter/service.py) — خدمة متكاملة تجمع التحقق الأمني والبحث الهجين وتوجيه النماذج والتتبع مع اختبارات فورية.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **الأمان والصلاحيات (`RBAC + Injection`)** | 30% | منع أي تسرب عبر الأدوار أو عبر الكاش أو الحقن |
| **جودة الاسترجاع والتكامل متعدد الوسائط** | 25% | `Hybrid + RRF + Reranker` وفحص الملفات بالبايتات السحرية |
| **توجيه النماذج والكاش والمراقبة** | 25% | توفير التكلفة + تسجيل `Tracing` منقّح من PII |
| **حزمة التقييم والتوثيق** | 20% | اجتياز `Eval Suite` وتوثيق المعمارية والتشغيل |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على GitHub مع حزمة التقييم واختبارات الأمان (`0% leak rate`).
- [ ] تحقيق كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)
