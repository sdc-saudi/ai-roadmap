# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | إدارة الحالة والسياق

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء مدير سياق واعٍ بالذاكرة المؤقتة (`CacheAwareContextManager`) يحقق عدّ رموز فعلياً عبر `tiktoken` (`o200k_base`)، ورتابة صارمة لمعرفات `turn_id`، وثباتاً تشفيرياً لبادئة `prefix_sha256` عبر عمليات الضغط، وتلخيصاً إحصائياً عبر `numpy`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_state_context_checkpoint.py`](tests/test_state_context_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **رتابة `turn_id` بعد الإخلاء** | `100% unique` | تصاعد معرفات الدورات `[1..10]` دون أي تصادم مع الدورات المُخلاة بعد الضغط |
| **ثبات البادئة للذاكرة المؤقتة** | `hit_ratio == 1.0` | تطابق `prefix_sha256` ومحتوى `window[0]` قبل وبعد الإخلاء وتحديث `scratchpad` |
| **عدّ رموز `tiktoken` ثنائي اللغة** | `AR/EN > 1.15x` | قياس كمّي فعلي عبر `o200k_base` يثبت تضخم الرموز العربية مقابل الإنجليزية |
| **فرض سقف الميزانية وهامش المخرجات** | `total <= budget` | الالتزام الصارم بحد `max_context_tokens - reserve_output_tokens` وبقاء `INC-404` و`me-central-1` |
| **تقليم الأدوات وحجب PII الآمن** | `hex-safe` | تقليم مخرج الأداة الطويل وحجب الهوية والجوال السعودي ومفاتيح `sk-*` دون تشويه التجزئات الست عشرية |
| **تحليل الميزانية عبر `numpy`** | `12 / 12 passed` | اتساق مسح الميزانيات (`430`، `500`، `720`) وحساب المتوسط و`p95` بنجاح دون اتصال شبكي |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — فحص ثبات البادئة ورتابة الدورات (8 دقائق)
افحص [`examples/state_context_manager.py`](examples/state_context_manager.py) وتحقق من النقاط التالية:
1. كيف يضمن `FrozenPrefix.canonical_payload()` ثبات `prefix_sha256` حتى عند تمرير قائمة `tool_schemas` بترتيب مختلف؟
2. لماذا يؤدي تحديث `scratchpad` أو إخلاء `5` رسائل متتالية إلى بقاء `window[0]` دون تغيير بايت واحد؟
3. كيف يحمي `_next_turn_id += 1` سجل `CompactionEvent` من خطأ تكرار أرقام الدورات القديم (`len(self.messages) + 1`)؟

### المهمة 2 — تحليل أثر سقف السياق واللغة العربية عبر `numpy` (7 دقائق)
شغّل [`examples/state_context_manager.py`](examples/state_context_manager.py) وراجع:
1. نسبة التضخم المتوسطة والعظمى بين العربية والإنجليزية تحت `o200k_base`.
2. الفرق في `compactions_count` و`p95_tokens` عند تشغيل `run_budget_sweep([430, 500, 720], reserve_output_tokens=120)`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`budget_compaction_stress_challenge`):
1. أنشئ مديري سياق على السيناريو نفسه (`default_incident_turns()`) مع `reserve_output_tokens=120` و`keep_recent=2`:
   - إعداد مضغوط: `max_context_tokens=430` (`available_input_budget=310`).
   - إعداد مرجعي: `max_context_tokens=460` (`available_input_budget=340`).
2. ثبّت حقيقتي `ticket_id="INC-404"` و`region="me-central-1"`، وأضف رسالة أداة خام بطول يتجاوز `400` حرف.
3. أرجع قاموساً يقارن `compactions_count` و`p95_tokens` بين الميزانيتين ويتحقق من بقاء `prefix_sha256` متطابقاً و`total_input_tokens() <= available_input_budget` في الحالتين.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/state_context_manager.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_state_context_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `05`

- [ ] تشغيل [`examples/state_context_manager.py`](examples/state_context_manager.py) والتحقق من اجتياز جميع التأكيدات.
- [ ] اجتياز جميع اختبارات [`tests/test_state_context_checkpoint.py`](tests/test_state_context_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من اتساق أرقام الميزانيات (`430` مقابل `460`).
- [ ] التحقق من بقاء `prefix_cache_hit_ratio == 1.0` ورتابة `turn_id` بعد كل إخلاء.

[العودة إلى صفحة المحطة](README.md)
