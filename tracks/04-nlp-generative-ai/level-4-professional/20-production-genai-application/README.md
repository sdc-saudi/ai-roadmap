[⬅️ المحطة السابقة](../19-data-governance-and-privacy/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-production-genai-service-safety-tests/README.md)

---

# المحطة 20 — `Production GenAI application` | تطبيق ذكاء توليدي في بيئة الإنتاج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/20-production-genai-application/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_genai_app.py`](examples/production_genai_app.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تمثل هذه المحطة نقطة التقاء جميع مهارات المسار في **تطبيق ذكاء توليدي إنتاجي متكامل (`End-to-End Production GenAI App`)**: من تنقيح الخصوصية وحراسة الحقن عند البوابة، مروراً بالكاش والاسترجاع الموثق والاستشهاد والامتناع الآمن، وصولاً إلى فحص المخرجات وتسجيل مؤشرات مستوى الخدمة (`SLO`) والتكلفة في بيئة التشغيل.
الهدف هنا هو تحويل المكونات المنفصلة إلى تدفق خدمي واحد متين قابل للاختبار والمراقبة والتوسع.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ربط طبقات **الحماية (`Guard + PII Redaction`)** و**الكاش** و**الاسترجاع الموثق (`RAG`)** في تطبيق موحد.
2. تطبيق بوابة تحقق ما بعد التوليد (`Post-Generation Verifier`) تضمن صحة الاستشهادات وخلو الإجابة من البيانات الشخصية.
3. تتبع السجلات التشغيلية المجهولة وحساب مؤشرات الخدمة (**`p95 Latency`**، التكلفة الإجمالية، وفحص التسرب).
4. التحقق من استقرار العقود المهيكلة (`JSON Contract`) تحت الحالات الطبيعية والهجومية والأسئلة الخارجة عن النطاق.

---

## 3. الشرح المفاهيمي والتقني المركز

### المعمارية المتكاملة لتطبيق الذكاء التوليدي الإنتاجي

```mermaid
flowchart LR
    IN["User Query"] --> PII["1. PII Redaction + Injection Guard"]
    PII -- "Attack" --> BLK["403 Blocked"]
    PII -- "Safe" --> CSH{"2. Cache Hit?"}
    CSH -- "Yes" --> OUT["JSON Response + Telemetry"]
    CSH -- "No" --> RAG["3. Grounded RAG + Threshold Gate"]
    RAG -- "Low Sim" --> ABS["Safe Abstention"] --> OUT
    RAG -- "Grounded" --> VER["4. Citation & PII Post-Check"] --> OUT
    OUT --> SLO["5. SLO Summary (p95 · Cost · 0 Leaks)"]
```

### شروط الجاهزية قبل فتح الخدمة للمستخدمين (Production Readiness)

| الشرط | الحد المستهدف | كيف نتحقق منه آلياً؟ |
| :--- | :---: | :--- |
| **زمن الاستجابة `p95`** | ضمن حد مستوى الخدمة (`SLO`) المعتمد | قياس توزيع أزمنة `telemetry` في كل اختبار حمل |
| **تسرب `PII` في السجلات** | `0%` (صفر تسرب) | فحص السجلات بتعابير نمطية في `slo_summary()` |
| **صحة الاستشهادات والامتناع** | `100%` | التحقق من كل `[doc_id]` ومنع الإجابة دون دليل |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حفظ الاستعلام الأصلي في الكاش أو السجلات قبل تنقيح البيانات الشخصية (`PII`) | تبقى الأسرار داخل الذاكرة وملفات التتبع | استدعاء `redact_pii()` في السطر الأول قبل الكاش والاسترجاع |
| غياب لوحة ملخص `SLO` بعد دمج كل المكونات | تتدهور السرعة أو تتصاعد التكلفة بصمت مع الوقت | توفير دالة `slo_summary()` ومراقبتها في اختبارات التكامل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — تطبيق معارف معالجة اللغة في بناء أنظمة إنتاجية قابلة للتوسع وآمنة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تأمين تطبيقات الذكاء التوليدي وتشغيلها وحوكمتها في بيئة الإنتاج.

### ب) مصادر إضافية مختارة
- [OpenAI — Production Best Practices for LLM Apps](https://platform.openai.com/docs/guides/production-best-practices) — دليل عملي للتخزين المؤقت، المراقبة، وتصميم الواجهات الإنتاجية.
- [Google SRE Book — Service Level Objectives (SLOs)](https://sre.google/sre-book/service-level-objectives/) — المرجع الهندسي لضبط مؤشرات p95 وتوفر الخدمة في الإنتاج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *تجميع خط الإنتاج النهائي للذكاء التوليدي مع المراقبة والأمان.*
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *نقل تطبيق الذكاء التوليدي إلى بيئة تشغيل كاملة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل المثال تطبيق `ProductionGenAIApp` على 4 طلبات متتالية (موثّق مع PII، تكرار من الكاش، هجوم حقن، وسؤال خارج النطاق) ثم يطبع ملخص مؤشرات `SLO`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/production_genai_app.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تتبع أسباب الحظر وحساب معدل إصابة الكاش (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم تسلسل الحماية من `redact_pii` إلى `slo_summary`.
- [ ] التأكد من خلو السجلات والمخرجات من أي بيانات شخصية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/production_genai_app.py`](examples/production_genai_app.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الاستعداد لتتويج المسار عبر [مشروع المستوى المحترف](../project-production-genai-service-safety-tests/README.md).

---

[⬅️ المحطة السابقة](../19-data-governance-and-privacy/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-production-genai-service-safety-tests/README.md)
