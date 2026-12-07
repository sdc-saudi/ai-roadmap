[⬅️ المحطة السابقة](../17-permissions-and-sandboxing/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-governance-and-audit-trails/README.md)

---

# المحطة 18 — `Observability and incident handling` | المراقبة والتعامل مع الحوادث

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/18-observability-and-incident-handling/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 17 — الصلاحيات والعزل الأمني](../17-permissions-and-sandboxing/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/observability_killswitch.py`](examples/observability_killswitch.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في الإنتاج، لا تكفي سجلات الخادم التقليدية؛ لأن الوكيل قد يعود برمز `200 OK` لكنه استغرق `10` خطوات غير ضرورية أو دخل في حلقة متكررة وأوقفته آلية الحماية!
لذلك نراقب مؤشرات مخصصة للوكلاء (**`loop_rate` و`error_rate` و`p95_steps` و`p95_latency_ms`**) عبر نافذة متحركة، مع تصنيف فوري للحوادث (`SEV1` / `SEV2`) و**مفتاح إيقاف طارئ (`Kill-Switch`)** يحوّل الخدمة فوراً للمسار الاحتياطي الآمن.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب مؤشرات مراقبة الوكلاء الحقيقية (`error_rate`، `loop_rate`، `p95_steps`، `p95_latency_ms`).
2. تحديد عتبات التنبيه التلقائي للتمييز بين `SEV1` (تفعيل Kill-Switch) و`SEV2` (تحذير وتقييد).
3. توليد سجل حادث منظم يربط السبب المباشر بخطوات الاستجابة (`Incident Runbook`).
4. اختبار الانتقال من نافذة تشغيل صحية إلى نافذة متدهورة وتوثيق استجابة النظام.

---

## 3. الشرح المفاهيمي والتقني المركز

### مراقبة نافذة الوكلاء وإطلاق تنبيهات SEV1/SEV2 ومفتاح الإيقاف

```mermaid
flowchart LR
    EVT["AgentRunEvents Window"] --> AGG["Compute error_rate · loop_rate · p95_steps"]
    AGG --> SEV{"Threshold Check"}
    SEV -- "Normal" --> OK["HEALTHY SLO"]
    SEV -- "p95_steps > 8" --> S2["SEV2 Alert + Cap max_steps"]
    SEV -- "error > 5% or loop > 10%" --> S1["SEV1 Alert -> Activate Kill-Switch<br/>Route to Static Fallback"]
```

### مصفوفة مؤشرات مراقبة الوكلاء وإجراءات الاستجابة

| المؤشر | عتبة الخطر | إجراء الاستجابة المباشر |
| :--- | :--- | :--- |
| **`loop_rate`** | `> 10%` في النافذة | `SEV1`: تفعيل Kill-Switch ومراجعة أداة الدوران |
| **`error_rate`** | `> 5%` في النافذة | `SEV1`: تفعيل Kill-Switch والتحويل للمسار الثابت |
| **`p95_steps`** | `> 8` خطوات | `SEV2`: تنبيه المناوب وتقليص `max_steps` مؤقتاً |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| مراقبة أخطاء HTTP `500` فقط وتجاهل `loop_rate` | تتدهور تجربة المستخدم وتتصاعد الفاتورة دون إطلاق أي إنذار | اعتبار `loop_stopped` مقياس خطأ أولي في لوحة المراقبة |
| تشغيل الوكيل بدون `Kill-Switch` لحظي قابل للتفعيل برمجياً | يستمر الاستنزاف أثناء انتظار تعديل الكود وإعادة النشر | فصل زر الإيقاف الطارئ في الإعدادات الحية للتحويل الفوري للبديل الثابت |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — قياس سلوك الوكلاء في الإنتاج وبناء خطط الاستجابة للحوادث.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تشغيل ومراقبة تطبيقات الذكاء الاصطناعي ومؤشرات الاعتمادية.

### ب) مصادر إضافية مختارة
- [Google SRE Book — Managing Incidents](https://sre.google/sre-book/managing-incidents/) — منهجية إدارة الحوادث وتحديد أولويات SEV1/SEV2.
- [Evidently AI — Monitoring LLM Systems](https://www.evidentlyai.com/llm-guide/llm-monitoring) — أهم مؤشرات تتبع جودة واستقرار أنظمة الذكاء التوليدي.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *مراقبة السلوك في الإنتاج والاستجابة السريعة للحوادث.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *أدوات تشخيص إخفاق الوكلاء وإيقاف المسار عند الطوارئ.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحلل السكربت نافذتين من أحداث تشغيل الوكيل (صحية ومتدهورة)، ويحسب المقاييس المئوية `p95`، ويفعّل `SEV1` ومفتاح الإيقاف الطارئ تلقائياً مع خطة Runbook.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/observability_killswitch.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة كاشف تضخم التكلفة وإعادة ضبط مفتاح الإيقاف بعد التعافي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] مراقبة `loop_rate` و`error_rate` و`p95_steps` بدلاً من الاكتفاء بأخطاء HTTP.
- [ ] تفعيل `Kill-Switch` آلياً عند حوادث `SEV1` وتوثيق Runbook الاستجابة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/observability_killswitch.py`](examples/observability_killswitch.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-permissions-and-sandboxing/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-governance-and-audit-trails/README.md)
