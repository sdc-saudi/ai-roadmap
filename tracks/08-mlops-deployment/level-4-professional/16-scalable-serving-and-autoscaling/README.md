[⬅️ المحطة السابقة](../../level-3-advanced/15-llmops-and-inference-observability/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../17-reliability-and-disaster-recovery/README.md)

---

# المحطة 16 — `Scalable serving and autoscaling` | التقديم القابل للتوسع والتوسع التلقائي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/16-scalable-serving-and-autoscaling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 15 — عمليات النماذج اللغوية ومراقبة الاستدلال](../../level-3-advanced/15-llmops-and-inference-observability/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/autoscaling_serving_simulator.py`](examples/autoscaling_serving_simulator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في أحمال الإنتاج المتغيرة قد يرتفع معدل الطلبات (`RPS`) خلال دقائق إلى عشرة أضعاف في ساعات الذروة ثم يهبط ليلاً.  
توازن خدمات التقديم القابلة للتوسع بين الأداء والتكلفة عبر آليتين متكاملتين: **التجميع الدفعي الديناميكي (`Dynamic Micro-Batching`)** لتعظيم استغلال المعالج أو بطاقة الرسوميات (`GPU`) لكل دفعة، و**التوسع الأفقي التلقائي (`HPA-Style Autoscaling`)** مع نافذة تهدئة (`Cooldown`) تمنع تذبذب النسخ (`Flapping`) وتحافظ على حد الكمون المئيني (`p95 SLO`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق **التجميع الدفعي الديناميكي (`Micro-Batching`)** وفق حد أقصى لحجم الدفعة (`max_batch_size`) ومهلة انتظار قصوى (`max_wait_ms`).
2. نمذجة **خوارزمية توسع تلقائي شبيهة بنظام `Kubernetes HPA`** تعتمد على نسبة الإشغال (`Target Utilization`) وعمق الطابور (`Queue Depth`).
3. منع تذبذب عدد النسخ (`Thrashing / Flapping`) عبر تطبيق **استقرار الصعود وتبريد الهبوط (`Cooldown Window`)**.
4. قياس الكمون **`p95`** ومعدل الاستغلال مقابل حدود اتفاقية الخدمة (`SLO`) عبر موجة حمل كاملة.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار التجميع الدفعي والتوسع التلقائي (Serving & HPA Loop)

```mermaid
flowchart LR
    REQ["Incoming Traffic (RPS)"] --> Q["Request Queue"]
    Q --> MB["Dynamic Micro-Batcher<br/>(max_batch=8, wait<=12ms)"]
    MB --> REP["Model Replicas (1..N)"]
    Q --> HPA["HPA Controller<br/>(Utilization + Queue Pressure)"]
    HPA --> COOL{"Cooldown Elapsed?"}
    COOL -- "Yes" --> SCALE["Scale Replicas Up / Down"]
    COOL -- "No" --> HOLD["Hold Replica Count"]
```

### متغيرات التحكم الأساسية في التوسع التلقائي (`HPA`) والتجميع الدفعي

| المعامل | الدور الهندسي | أثر الإفراط أو التفريط |
| :--- | :--- | :--- |
| **`max_batch_size`** | أقصى عدد طلبات في تشغيل واحد | رفعه كثيراً يزيد الانتظار، وخفضه يهدر طاقة الحساب |
| **`target_utilization`** | نسبة الإشغال المستهدفة (مثل `0.70`) | قريب من `1.0` لا يترك هامشاً للارتفاعات المفاجئة |
| **`scale_down_cooldown`** | مدة الانتظار قبل خفض النسخ | غيابه يسبب إطفاءً وتشغيلاً متكرراً (`Flapping`) يضر بالكمون |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| التوسع اعتماداً على `CPU%` فقط لخدمة GPU أو استدلال مقيد بالطابور | تأخر التوسع رغم امتلاء الطابور وارتفاع كمون `p95` | تضمين **عمق الطابور (`Queue Depth`)** ومعدل الطلبات في حساب النسخ |
| خفض عدد النسخ فور انخفاض الحمل في ثانية واحدة | فشل معالجة الموجة التالية خلال زمن تشغيل الحاوية الجديدة | فرض نافذة تبريد (`Cooldown`) عند الهبوط وتوسع استباقي عند الصعود |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — تحجيم البنية التحتية للتقديم وموازنة الكمون مع القدرة الاستيعابية (Throughput).
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تصميم خدمات الاستدلال عالية التوسع وتقنيات التجميع الدفعي الديناميكي.

### ب) مصادر إضافية مختارة
- [Kubernetes — Horizontal Pod Autoscaling (HPA)](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) — المرجع القياسي لمعادلة حساب النسخ ونوافذ الاستقرار.
- [Google SRE Book — Handling Overload](https://sre.google/sre-book/handling-overload/) — حماية الخدمات من تراكم الطوابير وانهيار الكمون تحت الذروة.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Certified Kubernetes Administrator (CKA) Prep](https://www.youtube.com/watch?v=Fr9GqFwl6NM) *(EN)* — *التوسع التلقائي وإدارة العناقيد للحاويات في Kubernetes.*
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *موازنة الأحمال وضمان التوافر العالي عند ذروة الطلب.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي التطبيق موجة حمل تصاعدية ثم هابطة (`18` فترة زمنية)، ويطبّق محرك `MicroBatcher` مع متحكم `HPAAutoscaler` لحساب النسخ المطلوبة وتثبيت الكمون `p95` تحت `SLO = 180ms`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/autoscaling_serving_simulator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فصل الحمل (Load Shedding) ومنع تجاوز الطابور (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين حجم الدفعة وزمن الانتظار والقدرة الاستيعابية (`Throughput`).
- [ ] استيعاب دور نافذة التبريد (`Cooldown`) في استقرار التوسع التلقائي (`HPA`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/autoscaling_serving_simulator.py`](examples/autoscaling_serving_simulator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-llmops-and-inference-observability/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../17-reliability-and-disaster-recovery/README.md)
