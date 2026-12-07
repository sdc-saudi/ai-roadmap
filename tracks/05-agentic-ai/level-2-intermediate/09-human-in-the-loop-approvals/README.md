[⬅️ المحطة السابقة](../08-memory-and-retrieval/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-agent-test-cases/README.md)

---

# المحطة 09 — `Human-in-the-loop approvals` | الموافقات البشرية داخل الحلقة (HITL)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-2-intermediate/09-human-in-the-loop-approvals/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — الذاكرة والاسترجاع للوكلاء](../08-memory-and-retrieval/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

منح الوكيل صلاحية تنفيذ إجراءات لا رجعة فيها (مثل تحويل مبالغ، إرسال بريد خارجي، أو حذف قواعد بيانات) دون مراجعة بشرية يرفع خطر الأخطاء المكلفة.
تعتمد معمارية **الموافقة البشرية داخل الحلقة (`HITL`)** على تصنيف الخطورة ديناميكياً: الإجراءات منخفضة المخاطر تمر فوراً، بينما تتوقف الإجراءات المتوسطة والعالية عند **نقطة حفظ (`Approval Checkpoint`)** حتى يقررها المراجع بالموافقة أو الرفض.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصنيف خطورة استدعاءات الأدوات (`LOW`، `MEDIUM`، `HIGH`) بناءً على نوع الأداة وحجم الأثر.
2. تعليق التنفيذ الآلي وإنشاء نقطة موافقة (`ApprovalCheckpoint`) تعرض معاينة واضحة للإجراء.
3. استئناف التنفيذ المعلق عند الموافقة (`APPROVED`) أو إلغاؤه بأمان عند الرفض (`REJECTED`) مع توثيق هوية المراجع.
4. منع إعادة تنفيذ أو تغيير قرار نقطة موافقة مغلقة مسبقاً (`Idempotent Resolution`).

---

## 3. الشرح المفاهيمي والتقني المركز

### آلة حالات نقطة الموافقة البشرية (HITL State Machine)

```mermaid
stateDiagram-v2
    [*] --> RiskCheck: Action Submitted
    RiskCheck --> Executed: Risk == LOW
    RiskCheck --> PENDING: Risk in {MEDIUM, HIGH}
    PENDING --> APPROVED: Human Approves
    PENDING --> REJECTED: Human Rejects
    APPROVED --> Executed: Resume Tool Execution
    REJECTED --> [*]: Safe Abort + Audit Log
    Executed --> [*]
```

### سياسة تصنيف المخاطر في بوابة HITL

| مستوى الخطورة | أمثلة نموذجية | السلوك الافتراضي للبوابة |
| :--- | :--- | :--- |
| **`LOW`** | قراءة رصيد، استعلام حالة، استرداد `< 100 SAR` | تنفيذ تلقائي فوري + تسجيل حدث |
| **`MEDIUM`** | إرسال بريد للعملاء، تعديل إعداد غير حرج | إيقاف مؤقت بانتظار تأكيد مشغل |
| **`HIGH`** | استرداد مالي كبير، حذف بيانات، تغيير صلاحيات | إلزامي موافقة صريحة + سبب موثق من المراجع |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| طلب موافقة بشرية على كل استدعاء قراءة بسيط | إرهاق المراجعين (`Approval Fatigue`) فيوافقون تلقائياً دون قراءة | قصر بوابات HITL على الإجراءات ذات الأثر الخارجي أو المالي أو التدميري |
| تنفيذ الأداة ثم طلب الموافقة شكلياً أو عدم التحقق من تكرار الاعتماد | تنفيذ مزدوج أو فقدان جدوى البوابة | تعليق التنفيذ قبل استدعاء الدالة ومنع استئناف نقطة غير معلّقة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — دمج نقاط التحكم البشرية داخل مسارات الوكلاء لتوازن الأتمتة والأمان.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم تجارب المراجعة البشرية ومعاينة قرارات النموذج قبل التنفيذ.

### ب) مصادر إضافية مختارة
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — إرشادات التوقف عند نقاط المراجعة البشرية في المهام عالية الأثر.
- [OWASP LLM Top 10 — Excessive Agency](https://genai.owasp.org/llm-top-10/) — لماذا تمثل الموافقات البشرية خط الدفاع الرئيسي ضد الصلاحية المفرطة.


### ج) شروحات فيديو مختارة (YouTube)
- [Ansh Lamba — LangGraph Complete Course (Zero to Hero)](https://www.youtube.com/watch?v=DtW_Lc9hYoU) *(EN)* — *تطبيق نقاط التوقف والموافقة البشرية قبل الإجراءات الحساسة.*
- [IBM Technology — Understanding AI Agent Hallucination](https://www.youtube.com/watch?v=bNRhppHct54) *(EN)* — *لماذا تشكل الرقابة البشرية صمام أمان أساسياً للوكلاء.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطبّق المثال وكيل بوابة `HITL` يصنّف الاستعلامات والاستردادات الصغيرة كمنخفضة المخاطر، ويوقف الاستردادات الكبيرة وحذف الجداول عند نقاط مراجعة قابلة للاستئناف أو الرفض.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/hitl_approval_gate.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص حد أقصى للموافقة وتجربة منع إعادة تنفيذ قرار مغلق (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تصنيف المخاطر الديناميكي حسب الأداة وقيمة المعاملات.
- [ ] تطبيق دورة `PENDING -> APPROVED/REJECTED` دون تنفيذ مكرر.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-memory-and-retrieval/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-agent-test-cases/README.md)
