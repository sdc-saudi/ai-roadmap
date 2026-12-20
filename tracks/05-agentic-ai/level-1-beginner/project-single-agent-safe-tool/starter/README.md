# حزمة البداية — `safe_agent_pkg` | مشروع المستوى المبتدئ

حزمة `Python` معيارية متعددة الوحدات لمشروع **وكيل واحد مزود بأداة آمنة (`Single Agent with Safe Tools`)**، تجمع عقود `Pydantic v2` الصارمة، وعدّ رموز `tiktoken` (`o200k_base`)، وحماية `Idempotency-Key`، وحلقة `ReAct` ثنائية الوضع عبر `httpx` و`respx` VCR.

## بنية الحزمة

- [`pyproject.toml`](pyproject.toml) — تعريف الحزمة وتبعياتها الفعلية (`pydantic`، `httpx`، `respx`، `tiktoken`).
- [`safe_tool_agent.py`](safe_tool_agent.py) — نقطة الدخول السريعة التي تستدعي [`safe_agent_pkg/cli.py`](safe_agent_pkg/cli.py).
- [`safe_agent_pkg/schemas.py`](safe_agent_pkg/schemas.py) — عقود `Pydantic v2` الصارمة، والتحويل التكراري `enforce_openai_strict_schema()`، وحجب البيانات الشخصية السعودية بحدود hex آمنة.
- [`safe_agent_pkg/context.py`](safe_agent_pkg/context.py) — إدارة البادئة المجمدة (`FrozenPrefix` و`prefix_sha256`) وعداد `turn_id` الرتيب وعدّ رموز `tiktoken`.
- [`safe_agent_pkg/tools.py`](safe_agent_pkg/tools.py) — أدوات القراءة الآمنة وأداة إنشاء التذاكر المقيدة بمفتاح `Idempotency-Key` وحارس الرفض المسبق.
- [`safe_agent_pkg/provider.py`](safe_agent_pkg/provider.py) — عميل `httpx` الحي مع `resolve_api_key()` وموجّه شريط `respx` VCR للاختبار الحتمي.
- [`safe_agent_pkg/agent.py`](safe_agent_pkg/agent.py) — حلقة `SafeSingleToolAgent` مع التصحيح الذاتي، وكاشف الدورات `SHA-256`، وقواطع `max_steps` والرموز والتكلفة.
- [`safe_agent_pkg/evaluator.py`](safe_agent_pkg/evaluator.py) — تشغيل بوابة التقييم الذهبي على [`fixtures/golden_agent_cases.jsonl`](fixtures/golden_agent_cases.jsonl) (`14` حالة ثنائية اللغة).

## التشغيل السريع

```bash
# تشغيل بوابة التقييم الذهبي لعدد 14 حالة عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 safe_tool_agent.py --eval

# تشغيل حالة ذهبية واحدة (مثال: GC-06 لإنشاء تذكرة بمفتاح عدم تكرار)
PYTHONDONTWRITEBYTECODE=1 python3 safe_tool_agent.py --case GC-06

# تشغيل حزمة اختبارات القبول من مجلد المشروع
cd .. && PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

[العودة إلى صفحة المشروع](../README.md)
