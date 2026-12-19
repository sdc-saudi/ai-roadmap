[⬅️ المحطة السابقة](../../level-1-beginner/05-single-agent-mini-workflow/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-mcp-concepts-and-servers/README.md)

---

# المحطة 06 — `Planning and orchestration` | التخطيط والتنسيق (Planning & Orchestration)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/06-planning-and-orchestration/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 05 — سير عمل مصغر لوكيل واحد](../../level-1-beginner/05-single-agent-mini-workflow/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

المهام المعقدة نادراً ما تُحل في خطوة خطية واحدة؛ بل تحتاج إلى تفكيك الهدف إلى مهام فرعية ذات اعتماديات واضحة (**`Task DAG`**).
يتيح التخطيط القائم على الرسم البياني غير الدوري (`DAG`) تنفيذ الخطوات المستقلة بالتوازي في موجات (`Execution Waves`)، كشف الحلقات الدائرية قبل بدء التنفيذ، وإيقاف الخطوات التابعة بأمان إذا فشل أحد مصادرها.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحليل الهدف المعقد إلى عقد مهام (`TaskNode`) مع قائمة اعتماديات صريحة (`depends_on`).
2. ترتيب العقد طوبولوجياً عبر خوارزمية كان (`Kahn's Algorithm`) وتقسيمها إلى موجات تنفيذ متوازية.
3. اكتشاف الدورات الاعتمادية (`Cycles`) والمراجع المجهولة قبل تشغيل أي أداة.
4. تطبيق تمرير الفشل (`Failure Propagation`) لتخطي الخطوات اللاحقة بدلاً من تمرير بيانات تالفة.

---

## 3. الشرح المفاهيمي والتقني المركز

### تحويل الهدف إلى موجات تنفيذ طوبولوجية (DAG Waves)

```mermaid
flowchart LR
    G["Incident Goal"] --> W1A["Wave 1: fetch_logs"]
    G --> W1B["Wave 1: fetch_deploy"]
    W1A --> W2A["Wave 2: correlate_root_cause"]
    W1B --> W2A
    W1A --> W2B["Wave 2: check_sla_impact"]
    W2A --> W3["Wave 3: draft_report"]
    W2B --> W3
```

### أنماط التخطيط الشائعة للوكلاء

| النمط | آلية العمل | أبرز ميزة |
| :--- | :--- | :--- |
| **`Linear Plan-and-Execute`** | قائمة خطوات متتالية ثابتة | بساطة عالية وتتبع سهل |
| **`Dependency DAG`** | مهام متفرعة بموجات طوبولوجية | توازي المهام المستقلة + عزل الفشل |
| **`Re-planning`** | إعادة بناء الخطة عند تغير الملاحظة | مرونة عالية عند تعطل أداة أولية |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تشغيل خطوات لاحقة بمخرجات فارغة بعد فشل خطوة سابقة | تنتج تقارير مضللة أو قرارات مبنية على نقص بيانات | وسم العقد التابعة بالحالة `skipped_upstream_failed` ومنع تنفيذها |
| تجاهل التحقق من وجود دورات (`A -> B -> A`) في خطط النماذج | تعليق النظام أو انهيار الحلقة دون رسالة مفهومة | تشغيل فحص `topological_waves()` قبل أي تنفيذ |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [OpenAI Platform — Reasoning & Planning Best Practices](https://developers.openai.com/api/docs/guides/function-calling) — تنظيم استدعاءات الأدوات المتوازية والاعتمادية.
- [Anthropic — Building Effective AI Agents](https://www.anthropic.com/research/building-effective-agents) — أنماط التخطيط والتنسيق القابلة للتركيب في الأنظمة الوكيلة.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — شرح نمط Orchestrator-Workers وتقسيم المهام الديناميكية.
- [OpenAI Platform — Reasoning & Planning Best Practices](https://developers.openai.com/api/docs/guides/function-calling) — تنظيم استدعاءات الأدوات المتوازية والاعتمادية.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *تقسيم المهام المعقدة وتنسيق تنفيذها عبر الرسوم البيانية.*
- [freeCodeCamp.org — RAG & MCP Fundamentals Crash Course](https://www.youtube.com/watch?v=I7_WXKhyGms) *(EN)* — *دمج الاسترجاع المعزز مع بروتوكول MCP في الأنظمة الوكيلة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال مخططاً ومنسّقاً طوبولوجياً لحادث إنتاجي، مقسماً العمل إلى 3 موجات، مع اختبار فشل خطوة سابقة وكشف دورة اعتمادية.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/dag_planner_orchestrator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة عقدة إشعار نهائية والتحقق من فشل الاعتماد المفقود (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] بناء `TaskNode` وتوليد موجات `topological_waves()`.
- [ ] كشف الدورات ومنع التنفيذ على اعتماديات فاشلة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/dag_planner_orchestrator.py`](examples/dag_planner_orchestrator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-1-beginner/05-single-agent-mini-workflow/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../07-mcp-concepts-and-servers/README.md)
