[⬅️ المحطة السابقة](../14-security-and-secrets-management/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-scalable-serving-and-autoscaling/README.md)

---

# المحطة 15 — `LLMOps and inference observability` | عمليات النماذج اللغوية (LLMOps) ومراقبة الاستدلال

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/15-llmops-and-inference-observability/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — الأمن وإدارة الأسرار والمفاتيح](../14-security-and-secrets-management/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/llmops_telemetry_engine.py`](examples/llmops_telemetry_engine.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تختلف مراقبة استدلال النماذج اللغوية (`LLMOps Observability`) عن خدمات REST التقليدية؛ فالزمن الكلي لا يروي القصة كاملة في البث التدفقي (`Streaming`)، بل يهم المستخدم زمن ظهور **أول رمز (`TTFT`)** وسرعة توليد الرموز (**`Tokens/sec`**).  
بالإضافة إلى ذلك، يتطلب تشغيل عدة عملاء وإصدارات قوالب (`Prompt Versions`) ربط كل تتبع (`Trace`) بوسوم النسخة والعميل لحساب التكلفة بدقة وكشف تراجع الزمن (`p95 Latency Regression`) عند الترقية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. قياس مؤشرات استدلال النماذج اللغوية (`LLM`) الجوهرية: **`TTFT` (Time To First Token)** و**`Tokens/sec`** و**`Total Latency`**.
2. وسم التتبعات بإصدارات **`prompt_version`** و**`model_version`** ومعرّف المستأجر (`tenant_id`) لمراقبة التحديثات بدقة.
3. حساب **التكلفة التراكمية لكل مستأجر (`Cost per Tenant`)** ومراقبة اقتراب سقف الفوترة.
4. بناء **مخطط توزيع زمني (`Latency Histogram`)** وحساب المئين **`p95`** للمقارنة بين نسختين قبل الترقية الكاملة.

---

## 3. الشرح المفاهيمي والتقني المركز

### تشريح رحلة تتبع الاستدلال اللغوي (LLMOps Telemetry Flow)

```mermaid
flowchart LR
    REQ["Prompt + Tenant + Prompt/Model Version"] --> TTFT["Measure TTFT<br/>زمن أول رمز"]
    TTFT --> GEN["Stream Output Tokens<br/>حساب Tokens/sec"]
    GEN --> TAG["Attach Version & Cost Tags"]
    TAG --> HIST["Latency Histogram + p95 + Tenant Spend"]
    HIST --> CMP["Version Comparison Gate<br/>v1 vs v2"]
```

### مؤشرات الرصد الأساسية في LLMOps

| المؤشر | المعنى التشغيلي | لماذا نراقبه؟ |
| :--- | :--- | :--- |
| **`TTFT` (ms)** | الزمن من إرسال الطلب حتى ظهور أول رمز | يعكس إحساس المستخدم بالاستجابة الفورية وازدحام الطوابير |
| **`Tokens / sec`** | معدل تدفق الرموز بعد البداية | يكشف تشبّع الذاكرة (`KV-Cache`) أو بطء الخادم عند التحميل |
| **`Cost per Tenant`** | تكلفة رموز الإدخال والإخراج لكل عميل | يمنع استهلاك عميل واحد لميزانية المنصة كاملة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء بمتوسط الزمن (`Mean Latency`) دون `p95` والهيستوغرام | يخفي المتوسط بطئاً شديداً يضرب شريحة من الطلبات الطويلة | تسجيل هيستوغرام السلال وحساب `p95` و`p99` باستمرار |
| نشر `Prompt` أطول دون تسجيل `prompt_version` في التتبع | ارتفاع مفاجئ في الفاتورة أو زمن أول رمز (`TTFT`) دون معرفة أي تغيير تسبب به | إلزام وسم كل تتبع (`Trace`) بحقلَي `prompt_version` و`model_version` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — قياس زمن الاستجابة ومراقبة الأداء التشغيلي في الأنظمة الإنتاجية.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تشغيل ومراقبة تطبيقات النماذج اللغوية في الإنتاج (LLMOps & Observability).

### ب) مصادر إضافية مختارة
- [OpenTelemetry — Observability Primer (Traces & Metrics)](https://opentelemetry.io/docs/concepts/observability-primer/) — الأساس القياسي لبناء مقاطع التتبع (`Spans`) والتوزيعات التكرارية (`Histograms`) ومؤشرات الأداء.
- [Chip Huyen — Building LLM Applications for Production](https://huyenchip.com/2023/04/11/llm-engineering.html) — تحليل تحديات الكمون والتكلفة وإدارة نسخ الأوامر في الإنتاج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Production RAG with LangChain & Vector DBs](https://www.youtube.com/watch?v=mHxLXzYjQRE) *(EN)* — *مراقبة زمن الاستجابة واستهلاك الرموز في تطبيقات LLMOps.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *نقل النماذج اللغوية الكبيرة من التطوير إلى عمليات التشغيل.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك `LLMOpsTelemetryEngine` الذي يسجل استدلالات متعددة النسخ والمستأجرين، ويحسب `TTFT` و`tokens/sec` والتكلفة لكل مستأجر، ويبني هيستوغرام الكمون ومؤشر `p95` لمقارنة الإصدارات.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/llmops_telemetry_engine.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة كاشف تراجع النسخة الجديدة وحد الميزانية لكل مستأجر (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين `TTFT` والزمن الكلي ومعدل `Tokens/sec`.
- [ ] ربط كل طلب بوسوم `prompt_version` و`model_version` و`tenant_id`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/llmops_telemetry_engine.py`](examples/llmops_telemetry_engine.py) وإتمام [`assignment.md`](assignment.md).
- [ ] تتويج المستوى المتقدم عبر [مشروع المستوى — نظام مراقبة وتنبيهات انحراف النماذج](../project-monitoring-and-drift-alerts/README.md) أو الانتقال إلى [المحطة 16 في المستوى المحترف](../../level-4-professional/16-scalable-serving-and-autoscaling/README.md).

---

[⬅️ المحطة السابقة](../14-security-and-secrets-management/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-scalable-serving-and-autoscaling/README.md)
