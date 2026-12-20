# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الموافقات البشرية داخل الحلقة (`HITL`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتشغيل بوابة موافقات بشرية دائمة فوق `SQLite` و`LangGraph` (`interrupt()` / `Command(resume=...)`) تجمع بين التصنيف الديناميكي للمخاطر (نطاق `@sdc.sa` الداخلي مقابل الخارجي وشرائح الاسترداد)، وسقف الموافقة الفردية (`max_single_approval_sar`)، وربط المعاملات ببصمة `SHA-256` ضد `TOCTOU`، وانتهاء الصلاحية الرتيب (`TTL`)، ومنع إعادة التنفيذ أحادي الاستخدام.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_hitl_checkpoint.py`](tests/test_hitl_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التصنيف الديناميكي (`@sdc.sa` + شرائح الاسترداد)** | `LOW / MEDIUM / HIGH` | تنفيذ قراءة الرصيد وبريد `@sdc.sa` واسترداد `< 100 SAR` تلقائياً، وتعليق البريد الخارجي واسترداد `>= 100 SAR` والحذف |
| **سقف الموافقة الفردية (`Approval Ceiling`)** | `APPROVAL_CEILING_EXCEEDED` | حجب أي استرداد يتجاوز `max_single_approval_sar` قبل إنشاء تذكرة فردية |
| **إيقاف واستئناف `LangGraph` الحقيقي** | `interrupt() + Command(resume=...)` | تعليق التنفيذ عند عقدة المراجعة واستئنافه بالموافقة أو الرفض مع حفظ الحالة عبر `InMemorySaver` |
| **تبرير إلزامي للمخاطر العالية (`HIGH`)** | `RATIONALE_REQUIRED` | منع اعتماد استرداد `>= 5000 SAR` أو حذف جدول دون تبرير موثق غير فارغ |
| **الدفاع ضد `TOCTOU` ببصمة `SHA-256`** | `TOCTOU_ARGUMENT_MISMATCH` | ثبات البصمة عند إعادة ترتيب المفاتيح وحجب التنفيذ فور تعديل أي قيمة معامل عند الاستئناف |
| **انتهاء الصلاحية الرتيب (`Monotonic TTL`)** | `APPROVAL_EXPIRED` | رفض التذكرة فور تجاوز الساعة الرتيبة للمدة `ttl_seconds` |
| **منع إعادة الاستخدام واستمرارية `SQLite`** | `APPROVAL_ALREADY_CONSUMED` | رفض إعادة تنفيذ التذكرة المستهلكة أو المغلقة وبقاء التذاكر وبصماتها وسجل التدقيق بعد إعادة فتح البوابة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تتبع تصنيف المخاطر وسقف الموافقة الفردية (10 دقائق)
افحص [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) وتأكد من:
1. كيف يميّز `classify_risk()` بين البريد الداخلي المنتهي بالنطاق `@sdc.sa` (`LOW`) والبريد الخارجي (`MEDIUM`)، وبين شرائح `issue_refund` (`< 100` منخفضة، و`100..4999.99` متوسطة، و`>= 5000` عالية).
2. كيف يفرض `DurableHITLGate.evaluate_and_prepare()` سقف `max_single_approval_sar` ويحجب الطلب فوراً برمز `APPROVAL_CEILING_EXCEEDED` دون إنشاء تذكرة موافقة فردية.
3. كيف تتكامل عقدة `human_approval_node` في `build_hitl_graph()` مع `interrupt()` و`Command(resume=...)`.

### المهمة 2 — التحقق من دفاع `TOCTOU` و`TTL` ومنع الإعادة عبر إعادة التشغيل (10 دقائق)
شغّل [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) وراجع:
1. مطابقة `canonical_action_hash()` قبل التنفيذ وكيف يؤدي تعديل `amount_sar` من `850` إلى `8500` إلى تحويل حالة التذكرة إلى `TOCTOU_BLOCKED`.
2. أثر تقديم الساعة الرتيبة `mono_clock` في إصدار `APPROVAL_EXPIRED`، وأثر إعادة فتح `DurableHITLGate` على ملف `SQLite` نفسه في استمرار حجب `APPROVAL_ALREADY_CONSUMED`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`hitl_policy_and_ceiling_challenge`):
1. أنشئ بوابة `DurableHITLGate(max_single_approval_sar=3000.0, default_ttl_seconds=45.0, clock=...)` مع رسم `LangGraph` عبر `build_hitl_graph()`.
2. اختبر أربعة طلبات على التوالي:
   - بريد داخلي إلى `finance@sdc.sa` (يجب أن يُنفَّذ تلقائياً `AUTO_EXECUTED`).
   - بريد خارجي إلى `vendor@partner.sa` (يجب أن يتوقف `paused_for_approval` ثم يُعتمد ويُرفَض تكراره برمز `APPROVAL_ALREADY_CONSUMED`).
   - استرداد بمبلغ `4500 SAR` (يجب أن يُحجب فوراً برمز `APPROVAL_CEILING_EXCEEDED`).
   - استرداد بمبلغ `500 SAR` يُستأنف بمبلغ مزوّر `900 SAR` (يجب أن يُحجب برمز `TOCTOU_ARGUMENT_MISMATCH`).

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/hitl_approval_gate.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_hitl_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 10

- [ ] تشغيل [`examples/hitl_approval_gate.py`](examples/hitl_approval_gate.py) والتحقق من مسارات `LangGraph` ودفاعات `TOCTOU` و`TTL` والاستمرارية.
- [ ] اجتياز جميع `12` اختباراً في [`tests/test_hitl_checkpoint.py`](tests/test_hitl_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ثم الانتقال إلى [**المحطة 10 — حالات اختبار الوكلاء**](../10-agent-test-cases/README.md).

[العودة إلى صفحة المحطة](README.md)
