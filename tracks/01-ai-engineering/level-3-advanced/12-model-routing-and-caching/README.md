[⬅️ المحطة السابقة](../11-multimodal-integrations/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-prompt-injection-and-access-control/README.md)

---

# المحطة 12 — `Model routing and caching` | توجيه النماذج والتخزين المؤقت

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/12-model-routing-and-caching/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — التكامل متعدد الوسائط](../11-multimodal-integrations/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

استخدام أقوى وأغلى نموذج لجميع الاستفسارات—بما فيها الأسئلة المتكررة مثل «*ما أوقات الدعم؟*»—يرفع الفاتورة وزمن الاستجابة دون مبرر هندسي.  
يحقق **التخزين المؤقت (`Exact + Semantic Cache`)** مع **موجّه النماذج (`Model Router`)** خفضاً يتجاوز `60%–80%` في التكلفة والزمن: فالأسئلة المكررة دلالياً تعود من الذاكرة فوراً، والأسئلة البسيطة تذهب لنموذج صغير سريع (`Mini`)، ولا يُستدعى النموذج القوي (`Pro`) إلا للاستدلال المعقد أو المهام متعددة الخطوات.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم طبقتي تخزين مؤقت: مطابقة تامة (`Exact Hash Cache`) ومطابقة دلالية (`Semantic Cache`) بعتبة صارمة وزمن صلاحية (`TTL`).
2. عزل الكاش حسب الصلاحيات واللغة (`Namespace Isolation` مثل `tenant_id:role`) لمنع تسريب إجابة مستخدم إلى مستخدم آخر!
3. بناء موجّه نماذج (`Model Router`) يوزع الطلبات بين نموذج سريع منخفض التكلفة ونموذج متقدم بناءً على تعقيد الاستعلام.
4. قياس نسبة التوفير في التكلفة (`Cost Savings %`) ومعدل إصابة الذاكرة المؤقتة (`Cache Hit Rate`).

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار الطلب عبر الكاش والموجّه

```mermaid
flowchart LR
    Q["Query + Tenant/Role"] --> CACHE{"Semantic Cache Hit?<br/>(sim ≥ 0.92 & within TTL)"}
    CACHE -- "Yes" --> FAST["Instant Cached Reply ($0, < 5ms)"]
    CACHE -- "No" --> ROUTER{"Complexity Router"}
    ROUTER -- "Simple / FAQ" --> MINI["Mini Model ($0.15 / 1M)"]
    ROUTER -- "Reasoning / Code / Multi-doc" --> PRO["Pro Model ($2.50 / 1M)"]
```

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الخطير في الإنتاج | الحل الصحيح |
| :--- | :--- | :--- |
| استخدام عتبة تشابه منخفضة (`0.75`) في Semantic Cache | يرجع إجابة سؤال «*كيف أحذف حسابي؟*» لسؤال «*كيف أنشئ حساباً؟*» | فرض عتبة صارمة (`≥ 0.92`) واستثناء النفي والكيانات المتغيرة |
| مشاركة كاش واحد بين صلاحيات مختلفة | يتسرب رد مبني على ملف سري لمدير إلى موظف عادي! | تضمين `role` أو `acl_scope` في مفتاح وعزل الكاش دائماً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تحسين الكفاءة والتكلفة في تطبيقات النماذج اللغوية (`LLM`).
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — اختيار النماذج المناسبة لمراحل السلسلة المختلفة.

### ب) مصادر إضافية مختارة
- [OpenAI — Prompt Caching & Latency Optimization](https://platform.openai.com/docs/guides/prompt-caching) — تقليل تكلفة وزمن معالجة البادئات المتكررة.
- [Redis — Semantic Caching Architecture](https://redis.io/glossary/semantic-caching/) — مبادئ تصميم الذاكرة المؤقتة الدلالية وإدارة مدة الصلاحية (`TTL`).


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — *المفاضلة بين قدرات النماذج وزمن الاستجابة وتكلفتها.*
- [freeCodeCamp.org — Development with LLMs (OpenAI, Agents, Chroma)](https://www.youtube.com/watch?v=xZDB1naRUlk) *(EN)* — *تنظيم مسارات التنفيذ والذاكرة المؤقتة داخل تطبيقات الذكاء الاصطناعي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال نظام `RoutedCachedGateway` متكامل يحسب الوفورات المالية مقارنة بالاعتماد الكامل على النموذج الأغلى، مع اختبار عزل النطاقات (`role isolation`)، وانتهاء الصلاحية (`TTL`)، وعتبة الكاش الصارمة.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/router_and_semantic_cache.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار انتهاء `TTL` وإضافة تجاوز الكاش للاستعلامات اللحظية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين Exact Cache وSemantic Cache وضرورة العتبة الصارمة (`>= 0.92`).
- [ ] عزل الكاش حسب الصلاحية/المستأجر (`Role / Tenant Namespace`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-multimodal-integrations/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-prompt-injection-and-access-control/README.md)
