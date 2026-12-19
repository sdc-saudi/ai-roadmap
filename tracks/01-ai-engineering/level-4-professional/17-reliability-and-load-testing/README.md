[⬅️ المحطة السابقة](../16-cicd-and-containers/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-governance-and-cost-optimization/README.md)

---

# المحطة 17 — `Reliability and load testing` | الاعتمادية واختبارات التحمل

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/17-reliability-and-load-testing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — التكامل المستمر والحاويات](../16-cicd-and-containers/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

قد يجتاز التطبيق كل الاختبارات الوظيفية لطلب واحد، لكنه ينهار تحت `50` مستخدماً متزامناً!  
يقيس **اختبار التحمل (`Load Testing`)** سلوك الخدمة الفعلي عند التزامن العالي ومقارنته بأهداف مستوى الخدمة (**SLOs — Service Level Objectives**): مثل `p95 Latency <= 450ms`، ومعدل أخطاء `Error Rate <= 1%`، وإنتاجية `RPS` محددة قبل أي إطلاق إنتاجي.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التمييز بين **SLI** (المقياس الفعلي)، و**SLO** (الهدف الهندسي الداخلي)، و**SLA** (الالتزام التعاقدي).
2. بناء مولّد حمل غير متزامن (`Async Load Generator`) يحاكي تدفق عشرات الطلبات المتزامنة.
3. حساب مؤشرات **`p50` و`p95` و`p99`** و**`RPS`** ومعدل الأخطاء بدقة.
4. إصدار حكم آلي (`PASS / FAIL`) بمقارنة نتائج الاختبار مع حدود أهداف مستوى الخدمة (`SLO`) المعتمدة.

---

## 3. الشرح المفاهيمي والتقني المركز

### الفرق بين SLI و SLO و SLA

| المصطلح | المعنى | مثال واقعي في خدمة AI |
| :--- | :--- | :--- |
| **SLI** *(Indicator)* | القيمة المقاسة فعلياً الآن | `p95 = 380ms`، ونسبة النجاح `99.4%` |
| **SLO** *(Objective)* | العتبة المستهدفة قبل أن يتدخل الفريق | يجب أن يبقى `p95 <= 450ms` والنجاح `>= 99%` |
| **SLA** *(Agreement)* | الاتفاق التعاقدي مع العميل | توافرية شهرية `99.5%` مع تعويض عند الإخلال |

```mermaid
flowchart LR
    GEN["Async Load Generator (N Concurrent Users)"] --> SVC["Target AI Service"]
    SVC --> COLLECT["Collect Latencies & Status Codes"]
    COLLECT --> CALC["Compute p50 / p95 / p99 / RPS / Error%"]
    CALC --> SLO{"Meets SLO?"}
    SLO -- "Yes" --> GO["Release Approved"]
    SLO -- "No" --> FIX["Tune Concurrency / Cache / Capacity"]
```

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| اختبار التحمل على 100 طلب متطابق تماماً | يتدخل التخزين المؤقت (`Cache`) ويعطي سرعة وهمية (`1ms`) تخفي بطء النموذج! | تنويع الاستعلامات (`Cache-Busting Mix`) لمحاكاة التوزيع الحقيقي |
| الاكتفاء بمتوسط الزمن (`Average Latency`) | يخفي تجمد الذيل (`p99`) الذي يسبب انتهاء المهل الزمنية | اشتراط حدود صريحة على `p95` و`p99` في اختبارات أهداف مستوى الخدمة (`SLO`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Google SRE Book — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) — المرجع الذهبي لتعريف `SLI / SLO / SLA` وميزانيات الأخطاء (`Error Budgets`).
- [Langfuse — Open-Source LLM Observability Docs](https://langfuse.com/docs) — رصد الاعتمادية ومؤشرات SLO والكمون تحت أحمال التشغيل.

### ب) مصادر إضافية مختارة
- [Locust Documentation (Python Load Testing)](https://docs.locust.io/en/stable/) — أداة اختبار حمل قياسية بلغة بايثون للأنظمة الإنتاجية.



### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *نشر وإدارة الحاويات والخدمات السحابية على Kubernetes.*
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *بناء خدمات FastAPI الإنتاجية وتوثيق العقود.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مولّد حمل غير متزامن يرسل `40` طلباً متزامناً ويحسب `p50`، و`p95`، و`p99`، و`RPS` ومعدل الأخطاء، ثم يتحقق من مطابقتها لأهداف `SLO` المحددة.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/load_and_slo_tester.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة مستويات التوازي وإضافة حد `max_p99_ms` في `SLOConfig` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز الواضح بين `SLI` و`SLO` و`SLA`.
- [ ] حساب `p95` و`p99` ومعدل الأخطاء تحت ضغط متزامن وتطبيق فحص أهداف مستوى الخدمة (`SLO`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-cicd-and-containers/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-governance-and-cost-optimization/README.md)
