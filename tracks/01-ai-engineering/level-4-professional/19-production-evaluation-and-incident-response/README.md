[⬅️ المحطة السابقة](../18-governance-and-cost-optimization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-production-ai-service-monitoring/README.md)

---

# المحطة 19 — `Production evaluation and incident response` | التقييم الإنتاجي والاستجابة للحوادث

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/19-production-evaluation-and-incident-response/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 18 — الحوكمة وتحسين التكلفة](../18-governance-and-cost-optimization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/incident_monitor_and_runbook.py`](examples/incident_monitor_and_runbook.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في بيئة الإنتاج، حتى أفضل الأنظمة تتعرض لحوادث: تغيير مفاجئ في سلوك مزوّد النموذج، ارتفاع معدل أخطاء التنسيق، موجة استعلامات غريبة (`Topic Drift`)، أو ارتفاع مفاجئ في التكلفة.  
يضمن **التقييم الإنتاجي المستمر والاستجابة للحوادث (`Incident Response`)** اكتشاف الانحرافات مبكراً عبر نوافذ مراقبة متحركة (`Rolling Windows`)، واتباع دليل استجابة واضح (`Runbook`: `SEV1 / SEV2`)، والأهم: **تحويل كل حادث إنتاجي حقيقي إلى حالة اختبار دائمة في مجموعة التقييم (`Eval Set`)** حتى لا يتكرر أبداً!

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. مراقبة الجودة والأخطاء والتكلفة عبر نوافذ مراقبة متحركة (`Rolling Window Telemetry Monitor`).
2. تصنيف الحوادث آلياً إلى مستويات الخطورة (**`SEV1`** الحرج مقابل **`SEV2`** التحذيري) مع إطلاق إجراءات التخفيف المناسبة.
3. تنفيذ خطوات الاستجابة للحوادث (`Detect → Triage → Mitigate / Rollback → Postmortem`).
4. تحويل أي حادث موثق تلقائياً إلى حالة اختبار تراجع جديدة (`Incident-to-Eval-Case`) تُضاف لمجموعة الاختبارات الذهبية.

---

## 3. الشرح المفاهيمي والتقني المركز

### حلقة التقييم المستمر والتعلم من الحوادث

```mermaid
flowchart LR
    PROD["Production Traffic Telemetry"] --> WIN["Rolling Window Analyzer"]
    WIN --> ALERT{"Threshold Breached?"}
    ALERT -- "No" --> OK["Healthy SLO"]
    ALERT -- "Yes (SEV1 / SEV2)" --> MIT["Mitigate (Rollback Prompt / Switch Fallback)"]
    MIT --> POST["Postmortem + Convert Incident to Eval Case"]
    POST --> CI["Add to Golden CI Regression Suite"]
```

### مستويات الخطورة القياسية (Incident Severity Levels)

| المستوى | الشرط المرجعي | زمن الاستجابة وإجراء التخفيف الفوري |
| :---: | :--- | :--- |
| **`SEV1`** | معدل الفشل `> 5%` أو تسرّب أمان أو تعطل كامل | استجابة فورية (< 15د): التراجع لآخر نسخة مستقرة (`Rollback`) أو التحويل للاحتياطي |
| **`SEV2`** | ارتفاع `p95` أو تراجع جودة الامتناع أو اقتراب سقف الميزانية | استجابة خلال ساعات: ضبط العتبة أو التوجيه والتحليل في Postmortem |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| الاكتفاء بإعادة تشغيل الخادم دون كتابة Postmortem بلا لوم (`Blameless`) | يتكرر نفس العطل كل شهر دون سد الجذر السببي | تحويل كل حادث حقيقي إلى `EvalCase` جديد داخل مستودع الاختبارات |
| غياب زر تراجع سريع (`Instant Prompt/Config Rollback`) | يستغرق إصلاح تراجع الأمر (`Prompt`) ساعات من البناء والنشر | حفظ إصدارات الإعدادات والأوامر (`Prompts`) بشكل منفصل قابل للتراجع الفوري |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — حلقة التقييم المستمر والتحسين من أخطاء الإنتاج.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تشغيل وصيانة تطبيقات الذكاء الاصطناعي التوليدي.

### ب) مصادر إضافية مختارة
- [Google SRE Book — Managing Incidents & Blameless Postmortems](https://sre.google/sre-book/managing-incidents/) — الدليل القياسي لهندسة الاستجابة للحوادث.
- [Evidently AI — Monitoring LLM Systems in Production](https://www.evidentlyai.com/llm-guide/llm-monitoring) — مؤشرات رصد الانحراف وتراجع الجودة المستمر.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *رصد الحوادث التشغيلية وانحراف الجودة بعد الإطلاق.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *تشخيص حالات الإخفاق في الأنظمة الإنتاجية ومعالجتها.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محرك مراقبة إنتاجياً يحلل أحداث الطلبات الحية، ويطلق تنبيهات `SEV1` و`SEV2` تلقائياً عند تجاوز عتبات الخطأ أو الصرف أو الجودة، ثم يولّد تلقائياً حالة اختبار JSON جديدة (`Incident → Eval Case`) لمنع تكرار الخطأ.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/incident_monitor_and_runbook.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة كاشف إخفاق الاستشهادات (`BROKEN_CITATIONS`) وتوليد حالة اختبار للحادث (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين مستويات الحوادث (`SEV1` / `SEV2`) وإجراءات التخفيف الفورية.
- [ ] تحويل حوادث الإنتاج مباشرة إلى حالات اختبار دائمة في حزمة التكامل المستمر (`CI`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/incident_monitor_and_runbook.py`](examples/incident_monitor_and_runbook.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-governance-and-cost-optimization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-production-ai-service-monitoring/README.md)
