[⬅️ المحطة السابقة](../../level-3-advanced/15-safety-and-bias-assessment/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-inference-efficiency-and-quantization/README.md)

---

# المحطة 16 — `LLM system architecture` | معمارية أنظمة النماذج اللغوية الكبيرة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/16-llm-system-architecture/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتقدم — المحطات `11`–`15`](../../level-3-advanced/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/llm_gateway_architecture.py`](examples/llm_gateway_architecture.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في الأنظمة الاحترافية لا تتصل التطبيقات مباشرة بنموذج واحد ثابت، بل تمر الطلبات عبر **بوابة موحدة (`LLM Gateway`)** تدير الحماية والأداء والتكلفة والاعتمادية معاً.
تجمع هذه البوابة بين: **حراسة المدخلات (`Guardrails`)** قبل استهلاك الرموز، **التخزين المؤقت الدلالي (`Semantic Cache`)** لخدمة الأسئلة المتكررة بتكلفة `0$`، **موجّه النماذج (`Complexity Router`)** لتوجيه المهام البسيطة إلى `Mini` والمعقدة إلى `Pro`، و**التبديل التلقائي (`Fallback`)** عند تعطل المزوّد الأساسي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم معمارية **بوابة نماذج لغوية (`LLM Gateway`)** متعددة الطبقات.
2. بناء **تخزين مؤقت دلالي (`Semantic Cache`)** يلتقط الأسئلة المتشابهة حتى مع اختلاف طفيف في الصياغة.
3. تنفيذ **موجّه تعقيد (`Complexity Router`)** يوازن بين التكلفة (`Mini`) والاستنتاج العميق (`Pro`).
4. دمج **مسار احتياطي تلقائي (`Fallback Adapter`)** وتسجيل تكلفة وزمن كل طلب.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية بوابة النماذج اللغوية في الإنتاج (LLM Gateway)

```mermaid
flowchart LR
    REQ["Client Request"] --> GRD["1. Input Guardrail<br/>(Length & Injection)"]
    GRD -- "Blocked" --> BLK["403 Blocked ($0)"]
    GRD -- "Safe" --> CACHE{"2. Semantic Cache<br/>(Sim >= 0.88)?"}
    CACHE -- "Hit" --> HIT["Cached Reply ($0 · < 1ms)"]
    CACHE -- "Miss" --> RTR["3. Complexity Router<br/>(Mini vs Pro)"]
    RTR --> PRV{"4. Primary Provider OK?"}
    PRV -- "Yes" --> OUT["Reply + Telemetry"]
    PRV -- "Outage" --> FB["Fallback Model"] --> OUT
```

### لماذا نضع البوابة بين التطبيق والمزوّد؟
- **الاستقلالية عن مزوّد واحد:** تغيير النموذج أو إضافة مزوّد احتياطي يتم في مكان واحد دون تعديل منطق التطبيق.
- **التحكم الفوري بالميزانية:** نسبة إصابة كاش `30%` مع توجيه `70%` من الطلبات إلى `Mini` تخفض الفاتورة الشهرية بأكثر من `65%`.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تخزين الإجابات في الكاش بنص حرفي فقط (`Exact String Match`) | تفشل مطابقة السؤال إذا أضاف المستخدم علامة استفهام أو مسافة | استخدام `Semantic Cache` على التمثيلات المتجهية مع عتبة ثقة عالية (`>= 0.88`) |
| إرسال الأسئلة البسيطة لنموذج `Pro` المكلف والبطيء | ارتفاع الفاتورة وتأخر الاستجابة بلا عائد جودة حقيقي | تطبيق `Complexity Router` يفصل الأسئلة المباشرة عن التحليل المعقد |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — هندسة أنظمة الذكاء التوليدي من البوابة الخلفية إلى المراقبة الإنتاجية.
- [Natural Language Processing Specialization](https://www.deeplearning.ai/specializations/natural-language-processing) — المرجع التأسيسي لأنظمة النماذج اللغوية وتقييمها المتقدم.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents & LLM Workflows](https://www.anthropic.com/research/building-effective-agents) — دليل عملي لتصميم الأنظمة الموجهة بالموجّه (`Router`) والخطوط المعيارية حول النماذج.
- [Chip Huyen — Building LLM Applications for Production](https://huyenchip.com/2023/04/11/llm-engineering.html) — تحليل معماري شامل لتحديات التكلفة والكمون والاعتمادية في الإنتاج.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(EN)* — *رؤية معمارية عميقة لتصميم أنظمة المحادثة والوكلاء.*
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *بناء البنية الخلفية الموزعة لخدمات النماذج اللغوية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال بوابة `LLMGateway` متكاملة تشمل حراسة المدخلات، الكاش الدلالي، الموجّه الذكي، والتحويل الاحتياطي عند تعطل النموذج الرئيسي.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/llm_gateway_architecture.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — عزل الكاش حسب الصلاحيات وإضافة ملخص التوفير المالي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم ترتيب الطبقات الأربعة داخل `LLMGateway` ولماذا يسبق `Guardrail` مرحلة الكاش.
- [ ] تتبع كيفية تقليل التكلفة إلى `0.0` عند `Semantic Cache Hit`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/llm_gateway_architecture.py`](examples/llm_gateway_architecture.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-safety-and-bias-assessment/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-inference-efficiency-and-quantization/README.md)
