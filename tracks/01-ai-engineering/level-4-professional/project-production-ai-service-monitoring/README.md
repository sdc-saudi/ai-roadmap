[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع المستوى المحترف — `Production-ready AI service with monitoring` | خدمة ذكاء اصطناعي جاهزة للإنتاج مع مراقبة

> **المسار:** هندسة الذكاء الاصطناعي (`AI Engineering`) · **المستوى:** المحترف (`Professional`)  
> **الشهادة المقترحة بعد الإنجاز:** [Microsoft AI-300 (MLOps & GenAIOps Engineer) or Cloud Professional](https://learn.microsoft.com/en-us/credentials/certifications/operationalizing-machine-learning-and-generative-ai-solutions/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

يمثل هذا المشروع التتويج النهائي لمسار **هندسة الذكاء الاصطناعي (`AI Engineering`)**: بناء خدمة AI متكاملة وجاهزة للإنتاج تجمع بين الجودة، الأمان، التحكم في التكلفة، والاعتمادية التشغيلية.  
الخدمة النهائية تستقبل الاستفسارات ضمن حدود معدل (`Rate Limit`) وتمررها على الكاش والموجّه ونظام `RAG` الآمن، وتصدر سجلات تتبع منقّحة (`PII-redacted Telemetry`)، وتعمل داخل حاوية Docker آمنة، ومحمية ببوابة `CI/CD` ودليل استجابة للحوادث (`Runbook`).

---

## 2. المعمارية المقترحة

```mermaid
flowchart LR
    U["Clients"] --> RL["Rate Limiter + Load Shedder"]
    RL --> SEC["Injection + RBAC Guard"]
    SEC --> CR["Scoped Cache + Mini/Pro Router"]
    CR --> RAG["Grounded RAG + Citations"]
    RAG --> MON["PII-Redacted Tracer + SLO Monitor"]
    MON --> ALERT["SEV1 / SEV2 Alerts + Runbook"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **الخدمة الأساسية والحاويات:** واجهة برمجية نظيفة (`FastAPI / Python`) مع `Dockerfile` محصّن (`Non-root` + `HEALTHCHECK` + بدون أسرار).
2. **الحماية والأداء والتكلفة:** تطبيق `TokenBucket`، و`Scoped Semantic Cache`، و`Model Router`، وحساب التكلفة والميزانية (`FinOps`).
3. **اختبارات التحمل وبوابة التكامل المستمر (`CI`):** اجتياز اختبار حمل مزدحم محققاً حدود أهداف مستوى الخدمة (`SLO`: `p95`، و`Error Rate`) واجتياز مجموعة التقييم الذهبية.
4. **المراقبة والحوادث:** مراقب نافذة متحركة يصدر تنبيهات `SEV1/SEV2` مع دليل [`runbook_template.md`](starter/runbook_template.md).

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية متكاملة:
- [`starter/README.md`](starter/README.md) — دليل التشغيل والتجهيز الإنتاجي.
- [`starter/app.py`](starter/app.py) — نواة الخدمة الإنتاجية مع Rate Limiter + Cache/Router + Telemetry + SLO/Alert Monitor.
- [`starter/runbook_template.md`](starter/runbook_template.md) — قالب دليل الاستجابة للحوادث (`Incident Runbook`).

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **المعمارية والحاويات وبوابة التكامل المستمر (`CI`)** | 25% | تصميم معياري، حاوية `Non-root`، وفحوصات CI تلقائية |
| **الاعتمادية واختبار التحمل (`SLO`)** | 25% | `Rate Limiting`، و`Load Shedding`، وقياس `p95/p99` تحت الضغط |
| **الحوكمة والتكلفة والأمان** | 25% | كاش وتوجيه موفّر للتكلفة + عزل صلاحيات + تنقيح PII |
| **المراقبة ودليل الحوادث والتوثيق** | 25% | تنبيهات `SEV1/SEV2` + `Runbook` واضح + توثيق شامل |

---

## 6. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار هندسة الذكاء الاصطناعي (`AI Engineering`)**! لمتابعة التعمق التخصصي:
- [**المسار 04 — اللغة والذكاء التوليدي (`NLP & Generative AI`)**](../../../04-nlp-generative-ai/README.md)
- [**المسار 05 — الوكلاء الأذكياء (`Agentic AI`)**](../../../05-agentic-ai/README.md)
- [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md)

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md)
