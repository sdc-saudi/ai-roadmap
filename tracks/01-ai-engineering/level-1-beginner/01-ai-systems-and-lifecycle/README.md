[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-model-apis-tokens-and-context/README.md)

---

# المحطة 01 — `AI systems & lifecycle` | أنظمة الذكاء الاصطناعي ودورة حياتها

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/01-ai-systems-and-lifecycle/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + Git + APIs` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

مهندس الذكاء الاصطناعي لا يكتفي باستدعاء نموذج لغوي في سطرين من الكود؛ بل يبني **نظاماً برمجياً متكاملاً** يحيط بالنموذج.  
الفرق بين عرض تجريبي سريع (`Demo`) ومنتج حقيقي في الإنتاج يكمن في الطبقات المحيطة باستدعاء النموذج: حراسة المدخلات (`Input Guard`)، بناء القالب (`Prompt Builder`)، التحقق من المخرجات (`Output Validator`)، والتسجيل والقياس (`Telemetry`) ثم دورة التحسين المستمرة عبر التقييم.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين **النموذج (`Model`)** كعنصر وحيد وبين **نظام الذكاء الاصطناعي (`AI System`)** متعدد الطبقات.
2. تصميم خط معالجة معياري (`InputGuard → PromptBuilder → ModelAdapter → OutputValidator → TelemetryLogger`).
3. تتبع دورة حياة تطبيقات النماذج اللغوية (`LLM`) من الصياغة والتجربة (`Offline Eval`) إلى الإطلاق والمراقبة (`Online Monitoring`).
4. فصل منطق النظام عن مزوّد النموذج باستخدام نمط `Adapter` ليسهل تبديل النماذج مستقبلاً.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية النظام حول النموذج (AI System Pipeline)

```mermaid
flowchart LR
    U["User Input"] --> G["1. InputGuard<br/>تنظيف + فحص حدود"]
    G --> P["2. PromptBuilder<br/>تجميع السياق والقالب"]
    P --> M["3. ModelAdapter<br/>استدعاء النموذج / Mock"]
    M --> V["4. OutputValidator<br/>فحص البنية والسياسة"]
    V --> T["5. TelemetryLogger<br/>تسجيل الزمن والتكلفة"]
    T --> R["Safe Response"]
```

### مراحل دورة حياة نظام الذكاء الاصطناعي (6 مراحل)
1. **تحديد المهمة ومقياس النجاح (`Framing & KPIs`):** ما الذي يُعد إجابة ناجحة وما هامش الخطأ المقبول؟
2. **جمع أمثلة التقييم الأولية (`Seed Eval Set`):** إنشاء `20–50` حالة واقعية قبل تحسين أي Prompt.
3. **بناء خط المعالجة الأساسي (`Baseline Pipeline`):** ربط الطبقات الخمس مع وضع بديل/احتياطي.
4. **الاختبار غير المتصل (`Offline Evaluation`):** قياس الجودة والزمن والتكلفة قبل الإطلاق.
5. **الإطلاق المتدرج (`Staged Rollout`):** تشغيل على شريحة صغيرة مع تفعيل السجلات والتنبيهات.
6. **حلقة التحسين (`Feedback Loop`):** تحويل إخفاقات الإنتاج الحقيقية إلى حالات اختبار دائمة.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ربط كود التطبيق مباشرة بحزمة التطوير (`SDK`) لمزوّد واحد | يصعب الانتقال لنموذج أرخص أو أسرع لاحقاً | تغليف استدعاء النموذج داخل `ModelAdapter` بواجهة موحدة |
| إطلاق النظام قبل وجود مجموعة تقييم (`Eval Set`) | يستحيل معرفة هل تحسن التعديل أم أفسد حالات سابقة | إنشاء مجموعة حالات اختبار مصغرة من اليوم الأول |
| غياب تسجيل الزمن والرموز (`Telemetry`) | مفاجآت في الفاتورة وبطء غير مفهوم للمستخدمين | تسجيل `latency_ms` و`tokens` و`status` لكل طلب |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Anthropic — Building Effective Agents & AI Workflows](https://www.anthropic.com/research/building-effective-agents) — مرجع عملي لاختيار المعمارية البسيطة أولاً حول النماذج.
- [OpenAI API — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — دليل هندسي مفتوح لتصميم وبناء أنظمة الذكاء الاصطناعي الإنتاجية.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents & AI Workflows](https://www.anthropic.com/research/building-effective-agents) — مرجع عملي لاختيار المعمارية البسيطة أولاً حول النماذج.
- [OpenAI Platform — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — قائمة الممارسات القياسية لنقل تطبيقات النماذج اللغوية (`LLM`) إلى الإنتاج.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — *نظرة شاملة على بنية أنظمة النماذج اللغوية ودورة حياتها.*
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — *هندسة النماذج اللغوية والتدريب الموزع وكفاءة الاستدلال والأنظمة الإنتاجية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحتوي التطبيق على محاكٍ كامل لخط معالجة نظام ذكاء اصطناعي بطبقاته الخمس (`InputGuard`، و`PromptBuilder`، و`ModelAdapter`، و`OutputValidator`، و`TelemetryLogger`) يعمل مجاناً بوضع `Offline Mock` مع قابلية ربط نموذج حي عند توفير مفتاح API.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ai_lifecycle_simulator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — بناء محوّل `StrictPriorityAdapter` وتشديد دالة `validate_output` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين استدعاء نموذج منفرد وبين معمارية نظام ذكاء اصطناعي متكامل.
- [ ] فهم دور كل طبقة من الطبقات الخمس في خط المعالجة ودورة الحياة ذات المراحل الست.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) وإتمام [`assignment.md`](assignment.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-model-apis-tokens-and-context/README.md)
