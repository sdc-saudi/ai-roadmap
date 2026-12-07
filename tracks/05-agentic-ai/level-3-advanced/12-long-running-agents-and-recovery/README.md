[⬅️ المحطة السابقة](../11-multi-agent-coordination/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-agent-evaluation-and-tracing/README.md)

---

# المحطة 12 — `Long-running agents and recovery` | الوكلاء طويلو التشغيل والتعافي من الأخطاء

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-3-advanced/12-long-running-agents-and-recovery/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — تنسيق الوكلاء المتعددين](../11-multi-agent-coordination/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المهام الطويلة التي تستغرق دقائق وتتضمن استدعاءات خارجية ومكلفة لا يصح أن تبدأ من الصفر إذا انقطع الاتصال في الخطوة الرابعة!
الحل هو **التنفيذ المتين بنقاط الحفظ (`Durable Checkpointing`)**: حفظ نتيجة كل خطوة في قاعدة بيانات (`SQLite`) بمجرد نجاحها، بحيث يتخطى التشغيل المستأنف الخطوات المنجزة (`Idempotent Resume`) ويكمل من نقطة التوقف بالضبط.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصميم جداول نقاط الحفظ (`runs` و`step_checkpoints`) في `SQLite`.
2. تنفيذ آلية الاستئناف التلقائي التي تقرأ الخطوات المكتملة وتعيد تمرير مخرجاتها للخطوات اللاحقة.
3. إثبات مبدأ التنفيذ مرة واحدة فقط (`Exactly-Once Effect`) عبر عدادات التحقق.
4. تسجيل حالة التشغيل (`RUNNING`، `CRASHED`، `COMPLETED`) بوضوح لتسهيل المراقبة.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة حفظ النقاط والتعافي بعد الأعطال (Checkpoint & Resume)

```mermaid
flowchart LR
    S1["Step 1: fetch_data"] --> CK1["Commit SQLite ckpt(s1)"]
    CK1 --> S2["Step 2: analyze"]
    S2 --> CK2["Commit SQLite ckpt(s2)"]
    CK2 --> CRASH["Crash at Step 3!"]
    CRASH -. "Resume same run_id" .-> LOAD["Load {s1, s2} from SQLite"]
    LOAD --> SKIP["Skip s1 & s2"]
    SKIP --> S3["Run Step 3: publish_report"]
    S3 --> DONE["Mark Run COMPLETED"]
```

### خصائص نظام الاستئناف الموثوق

| الخاصية | كيف تتحقق؟ | الفائدة العملية |
| :--- | :--- | :--- |
| **`Composite Primary Key`** | `PRIMARY KEY (run_id, step_key)` | يمنع تضارب وتشابك مخرجات التشغيلات المتوازية |
| **`Commit-Per-Step`** | حفظ مباشر فور انتهاء كل خطوة | أقل خسارة ممكنة للعمل عند الأعطال المفاجئة |
| **`Idempotent Re-run`** | تخطي أي `step_key` محفوظ في الجدول | تجنب تكرار الفواتير أو استدعاء APIs مكلفة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تخزين حالة التشغيل في متغيرات الذاكرة (`RAM`) فقط | تضيع كل الخطوات السابقة عند إعادة تشغيل العملية | تخزين نقاط الحفظ في مخزن دائم مثل `SQLite` أو قاعدة علائقية |
| عدم ربط نقطة الحفظ بمعرّف المهمة `run_id` ومعرّف الخطوة `step_key` | تداخل نتائج مستخدمين أو تعذّر الاستئناف الانتقائي | استخدام مفتاح مركب `(run_id, step_key)` وحفظ المخرجات بصيغة JSON |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — بناء مهام وكيلة ممتدة زمنياً مع نقاط استئناف مقاومة للأعطال.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تحسين اعتمادية الأنظمة الموزعة وحفظ الحالة الوسيطة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إدارة حالة المهام الطويلة واستئناف العمل عند الإخفاق.
- [Python Docs — sqlite3 Module](https://docs.python.org/3/library/sqlite3.html) — الاستخدام الموثوق لقواعد SQLite المدمجة والمعاملات.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *حفظ نقاط الاستعادة والتعافي من الانقطاع في المهام الطويلة.*
- [freeCodeCamp.org — Intro to MCP Servers with Python](https://www.youtube.com/watch?v=DosHnyq78xY) *(EN)* — *تصميم خوادم مستقرة تتعامل مع الأعطال وإعادة المحاولة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي المثال انهياراً مفاجئاً قبل الخطوة الثالثة، ثم يعيد تشغيل المهمة نفسها على قاعدة `SQLite`، مثبّتاً تنفيذ كل خطوة مرة واحدة فقط.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/durable_checkpoint_runner.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة دالة لإعادة التشغيل من نقطة محددة (Replay from Step) ومسح ما بعدها (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حفظ نقاط التقدم في `SQLite` بعد كل خطوة.
- [ ] استئناف التنفيذ عند الأعطال دون تكرار الخطوات المكتملة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-multi-agent-coordination/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-agent-evaluation-and-tracing/README.md)
