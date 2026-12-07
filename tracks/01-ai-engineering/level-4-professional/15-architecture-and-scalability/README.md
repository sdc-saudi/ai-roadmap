[⬅️ مشروع المستوى المتقدم](../../level-3-advanced/project-multimodal-rag-eval-suite/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../16-cicd-and-containers/README.md)

---

# المحطة 15 — `Architecture and scalability` | المعمارية وقابلية التوسع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/15-architecture-and-scalability/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتقدم — المحطات `10`–`14`](../../level-3-advanced/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/scalability_simulator.py`](examples/scalability_simulator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يتضاعف عدد المستخدمين عشر مرات في لحظة ذروة، تتجاوز المشكلة مجرد سرعة النموذج لتصبح مسألة **بقاء الخدمة مستقرة تحت الضغط**!  
تتطلب **المعمارية القابلة للتوسع** فصل المعالجة السريعة المتزامنة (`Fast Path`) عن المهام الثقيلة عبر الطوابير غير المتزامنة (`Queues`)، وتطبيق **تحديد المعدل (`Token-Bucket Rate Limiting`)**، وحماية الخدمة من الانهيار المتتالي عبر **تخفيف الحمل المقيّد (`Bounded Queues & Load Shedding`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تنفيذ خوارزمية **دلو الرموز (`Token-Bucket Rate Limiter`)** للتحكم في معدل طلبات كل مستأجر (`Tenant`).
2. تطبيق **طابور مقيّد السعة (`Bounded Queue`)** مع تخفيف الحمل (`Load Shedding` برموز HTTP `429/503`) بدلاً من نفاد الذاكرة (`OOM`).
3. التمييز بين المعالجة الفورية (`Interactive Chat`) والمعالجة الخلفية (`Background Doc Ingestion`).
4. محاكاة ارتفاع مفاجئ في الطلبات (`Traffic Spike`) وقياس الإنتاجية (`Throughput`) ومعدل الرفض الآمن.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية حماية التوسع وتخفيف الحمل

```mermaid
flowchart LR
    REQ["Traffic Spike"] --> RL{"Token-Bucket<br/>Rate Limiter"}
    RL -- "Tokens Exhausted" --> R429["429 Too Many Requests"]
    RL -- "Allowed" --> Q{"Bounded Queue<br/>(len < max_queue)?"}
    Q -- "Full" --> SHED["Load Shedding (503 Retry-After)"]
    Q -- "Queued" --> WP["Worker Pool (N Workers)"]
```

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الخطير عند الذروة | الحل الهندسي الصحيح |
| :--- | :--- | :--- |
| استخدام طابور غير محدود الحجم (`Queue(maxsize=0)`) | تتراكم آلاف الطلبات وتنهار الذاكرة أو ينتهي `Timeout` قبل معالجتها | تحديد `maxsize` صارم + رفض سريع (`Fast Fail`) ليظل النظام متجاوباً للطلبات المقبولة |
| تشغيل فهرسة الملفات الضخمة (`Ingestion`) داخل خادم الواجهة البرمجية (`API`) نفسه | يستهلك المعالج والذاكرة ويبطئ محادثات المستخدمين | فصل الفهرسة الثقيلة إلى `Background Workers / Queue` مستقلة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — مبادئ بناء الأنظمة القابلة للنمو.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تصميم مسارات المعالجة المتوازية والمستقرة.

### ب) مصادر إضافية مختارة
- [AWS Architecture Blog — Load Shedding & Graceful Degradation](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/) — مقال مرجعي شهير عن حماية الأنظمة أثناء ذروة الطلب.
- [Cloudflare — Token Bucket Rate Limiting Explained](https://www.cloudflare.com/learning/bots/what-is-rate-limiting/) — الشرح العملي لآليات تحديد المعدل.


### ج) شروحات فيديو مختارة (YouTube)
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *تصميم معمارية قابلة للتوسع من النموذج إلى السحابة.*
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *مفاهيم التوسع وتوزيع الأحمال لخدمات الإنتاج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي المثال موجتين من الطلبات: موجة طبيعية تعالجها مجموعة عمال غير متزامنين (`Worker Pool`) بالكامل، وموجة ضغط مفاجئ يفعّل عندها `TokenBucket` و`Bounded Queue` آلية الحماية الفورية دون انهيار.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/scalability_simulator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — محاكاة عزل المستأجرين وتغيير سعة الطابور (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلية عمل `Token-Bucket Rate Limiter` و`Bounded Queue Load Shedding`.
- [ ] فصل المهام الثقيلة عن مسار استجابة المستخدم الفورية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/scalability_simulator.py`](examples/scalability_simulator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ مشروع المستوى المتقدم](../../level-3-advanced/project-multimodal-rag-eval-suite/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../16-cicd-and-containers/README.md)
