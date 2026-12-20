# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | بوابات المزودين والتخزين المؤقت للموجه واستدعاء الأدوات

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات بناء بوابة موحدة لكل من OpenAI Responses API وAnthropic Messages API عبر `httpx` و`respx` و`tenacity`، تفرض ثبات بادئة التخزين المؤقت (`prefix_sha256`)، وتحسب الوفر الفعلي عبر `tiktoken`، وتوجّه ميزانية الاستدلال (`low/medium/high`) بحدود صارمة، وتنفّذ استدعاء أدوات أحادي الجولة متحقق منه عبر `Pydantic v2` (`extra="forbid"`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع الفحوص الآلية في [`tests/test_gateway_checkpoint.py`](tests/test_gateway_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **توحيد عقدي OpenAI وAnthropic** | `total_input_tokens == 2400` لكليهما | توحيد الحقول الشاملة في OpenAI والتراكمية في Anthropic في نموذج `NormalizedUsage` واحد |
| **ثبات البادئة وكشف كسر الكاش** | تطابق `prefix_sha256` + كشف `iso_timestamp` | ثبات البصمة عند تغير ترتيب الأدوات ودور المستخدم، وتغيرها فوراً مع تحذير عند حقن طابع زمني في `system_prompt` |
| **دقة حسابات وفر التخزين المؤقت** | `N* == 2` + وفر موجب فوق `45%` | حساب علاوة الكتابة (`1.25x`) وخصم القراءة (`0.10x` / `0.25x`) وإثبات نقطة التعادل من الطلب الثاني |
| **إعادة `429` والتحويل التلقائي `503`** | `429 -> 200` و`503 -> anthropic` | تعافي `429` عبر `tenacity`، ورفض `401` من المحاولة الأولى، وتحويل `503` تلقائياً إلى Anthropic |
| **توجيه ميزانية الاستدلال** | `low/medium/high` + خفض تلقائي + `BudgetGuardrailExceededError` | احترام حدود الكمون والكلفة ورفض الميزانيات المستحيلة بدلاً من تجاوز السقف المالي |
| **أمان استدعاء الأدوات أحادي الجولة** | تنفيذ الصحيح + رفض المجهول والزائد | تصدير مخططات مرتبة، وتنفيذ الأدوات المسجلة فقط، ورفض الأداة المجهولة أو الحقل الزائد أو JSON المعطوب بأمان |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة توحيد المزودين وبنية البادئة الثابتة (10 دقائق)
افحص [`examples/provider_gateway.py`](examples/provider_gateway.py) و[`examples/fixtures/recorded_gateway_cassette.json`](examples/fixtures/recorded_gateway_cassette.json)، وتأكد من الآتي:
1. كيف يفرز `build_stable_prompt_prefix()` مخططات الأدوات ويفصل `request_metadata` المتغيرة داخل دور المستخدم فقط.
2. كيف يعالج `normalize_provider_payload()` الفارق بين `usage.input_tokens` الشامل في OpenAI والحقول التراكمية في Anthropic.
3. كيف يتحقق `TypedToolRegistry.execute_single_turn()` من وجود الأداة في القائمة البيضاء ومن صحة المعاملات ضد `ConfigDict(extra="forbid")` قبل استدعاء الدالة.

### المهمة 2 — التحقق من مصفوفة التحويل التلقائي والقيود المالية والأمنية (15 دقيقة)
تحقق من تغطية الحالات الحرجة التالية في [`tests/test_gateway_checkpoint.py`](tests/test_gateway_checkpoint.py):

| الحالة | الإدخال أو حقن العطل | النتيجة المتوقعة |
| :--- | :--- | :--- |
| **1. تعافي `429` عابر** | `openai_status_sequence=[429, 429, 200]` | نجاح OpenAI في المحاولة الثالثة (`failover_used=False`) |
| **2. فشل مصادقة دائم `401`** | `openai_status_sequence=[401, 200]` | رفع `GatewayHTTPError(401)` فوراً بعد مكالمة واحدة فقط (`0` إعادة، `0` تحويل) |
| **3. انقطاع `503` مستمر** | `openai_status_sequence=[503, 503]` | التحويل التلقائي إلى Anthropic (`failover_used=True` و`attempted_providers=["openai", "anthropic"]`) |
| **4. استدعاء أداة غير مسجلة أو معامل زائد** | `run_shell_command` أو حقل `unauthorized_extra` | إرجاع `ToolCallResult` بحالة `rejected_unknown_tool` أو `rejected_invalid_args` دون تعطل البوابة |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. عرّف نموذج معاملات صارم `QuotaCheckArgs(BaseModel)` مع `ConfigDict(extra="forbid")` لحقل `tenant_id` (`pattern=r"^TEN-\d{3}$"`) وحقل `window_days` (`1..90`).
2. سجّل أداة قراءة فقط باسم `check_tenant_quota` داخل `TypedToolRegistry` جديد، وتحقق من نجاح استدعاء صحيح (`status == "executed"`) ومن رفض حقل زائد (`status == "rejected_invalid_args"`).

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الفحوص بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/provider_gateway.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_gateway_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال إلى المحطة 06

- [ ] تشغيل [`examples/provider_gateway.py`](examples/provider_gateway.py) ومراجعة بصمة `prefix_sha256` ووفر التخزين المؤقت لكل من OpenAI وAnthropic.
- [ ] اجتياز جميع اختبارات [`tests/test_gateway_checkpoint.py`](tests/test_gateway_checkpoint.py) (`10/10`) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] التمييز الواضح بين استدعاء الأدوات أحادي الجولة هنا وحلقات الوكلاء متعددة الخطوات في المسار `05`.

[العودة إلى صفحة المحطة](README.md)
