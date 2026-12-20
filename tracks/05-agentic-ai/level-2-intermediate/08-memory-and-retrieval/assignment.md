# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الذاكرة طويلة المدى والاسترجاع الهجين

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتشغيل مخزن ذاكرة هجين دائم فوق `SQLite` و`QdrantClient` يفصل بين الذاكرة العرضية والدلالية والإجرائية، ويطبّق تطبيع العربية وتلاشي الحداثة الأسي وحل التعارضات مع حفظ النسب وحجب التسميم و`PII` بحدود آمنة للسداسي عشري.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_memory_checkpoint.py`](tests/test_memory_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **الفصل الثلاثي للذاكرة (`Pydantic v2`)** | `3 / 3 kinds` | تخزين واسترجاع `episodic` و`semantic` و`procedural` بشكل مستقل ورفض الحقول الزائدة |
| **عزل المستأجرين قبل الاسترجاع (`Qdrant Filter`)** | `0 cross-tenant leaks` | منع ظهور أي سجل لمستأجر آخر حتى لو امتلك أعلى أهمية وتشابه |
| **تطبيع العربية والتضمين المتجهي (`NumPy`)** | `cosine > 0.6` | مطابقة استعلام غير مشكول مع نص مشكول يحوي همزات وتاء مربوطة وألفاً مقصورة |
| **تلاشي الحداثة الأسي ($2^{-\Delta t / t_{1/2}}$)** | `w(14)=0.50` | ترجيح الحدث الأحدث على الحدث المتقادم بدقة رياضية عند تشابه النص |
| **دمج الحقائق وحل التعارضات (`Lineage`)** | `1 active + audit chain` | استبدال الحقيقة القديمة (`superseded`) عند تكرار `fact_key` وإرجاع الحديثة فقط مع بقاء النسب |
| **حجب التسميم وحماية `PII` الآمنة للسداسي عشري** | `0 leaks / 0 false positives` | رفض حقن التعليمات (`EN/AR`) والهوية الوطنية السعودية و`IBAN` والجوال والمفاتيح مع قبول بصمات السداسي عشري |
| **استمرارية إعادة التشغيل وإعادة التعبئة** | `100% survived` | بقاء السجلات النشطة وسلسلة النسب بعد إغلاق وإعادة فتح `SQLite` و`Qdrant` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة طبقة الدمج وعزل المستأجرين (10 دقائق)
افحص [`examples/agent_memory_store.py`](examples/agent_memory_store.py) وتأكد من فهم:
1. كيف يبني `HybridAgentMemoryStore.search()` مرشّح `models.Filter` على `tenant_id` و`status == "active"` و`kind` قبل استدعاء `query_points()`.
2. كيف يحدّث `consolidate_fact()` حالة السجل السابق إلى `superseded` مع `superseded_by` داخل كل من `SQLite` و`Qdrant` في آنٍ واحد.
3. كيف يعيد `_rehydrate_qdrant_from_sqlite()` بناء فهرس `Qdrant` تلقائياً عند التشغيل من ملف `SQLite` دائم.

### المهمة 2 — التحقق من بوابة الأمان قبل الكتابة والتشذيب (10 دقائق)
شغّل [`examples/agent_memory_store.py`](examples/agent_memory_store.py) وتفحّص:
1. الفرق بين رفض رقم الهوية السعودية `1098765432` وبين قبول البصمة البرمجية `deadbeef1234567890abcd` بفضل الحدود `(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])`.
2. كيف يحوّل `prune_older_than(tenant_id, max_age_days)` السجلات المتقادمة إلى `status="pruned"` في `SQLite` و`Qdrant` ليخفيها عن البحث النشط دون حذفها من التدقيق.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`consolidate_and_prune_challenge`):
1. أنشئ نسخة مؤقتة من `HybridAgentMemoryStore(half_life_days=7.0)`.
2. أضف سجلّين بمفتاح `fact_key="support_hours"` لمستأجر `"tenant-khobar"` (القديم بعمر `20` يوماً والجديد بعمر `1` يوم) وسجلّاً عرضياً قديماً بعمر `40` يوماً.
3. نفّذ `prune_older_than("tenant-khobar", max_age_days=30.0, kind="episodic")` وتحقق أن البحث النشط يعيد فقط الحقيقة المحدثة وأن `get_lineage()` يحوي السجلين معاً.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_memory_store.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_memory_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 09

- [ ] تشغيل [`examples/agent_memory_store.py`](examples/agent_memory_store.py) والتحقق من نجاح جميع الاختبارات المدمجة واستمرارية إعادة التشغيل.
- [ ] اجتياز جميع `12` اختباراً في [`tests/test_memory_checkpoint.py`](tests/test_memory_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ثم الانتقال إلى [**المحطة 09 — الموافقات البشرية داخل الحلقة**](../09-human-in-the-loop-approvals/README.md).

[العودة إلى صفحة المحطة](README.md)
