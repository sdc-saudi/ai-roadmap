# حزمة البداية — مشروع المستوى المتقدم (`starter/multi_agent_pkg`)

تضم هذه الحزمة المعيارية التنفيذ الإنتاجي الكامل لنظام الوكلاء المتعددين وفق نمط **المنسّق والعمال (`Orchestrator-Workers`)** وحلقة **المقيّم والمحسّن (`Evaluator-Optimizer`)** فوق `LangGraph` مع التعافي المتين عبر `SQLite WAL` والتتبع القياسي عبر `OpenTelemetry` والدفاع متعدد الطبقات عبر `Dual-LLM` وحاكم الميزانية والكمون عبر `tiktoken`.

## هيكل الحزمة

- [`pyproject.toml`](pyproject.toml) — تعريف الحزمة واعتمادياتها الفعلية (`langgraph` و`opentelemetry-sdk` و`pydantic` و`tiktoken` و`httpx` و`respx` و`numpy`).
- [`multi_agent_system.py`](multi_agent_system.py) — نقطة الدخول التنفيذية الخفيفة (`CLI`).
- [`multi_agent_pkg/`](multi_agent_pkg/) — الوحدات المعيارية:
  - `schemas.py` — مخططات `Pydantic v2` وتحويل `OpenAI strict: true` التكراري.
  - `storage.py` — نقاط الحفظ في `SQLite WAL` مع الإيجار ورموز التسوير (`Fencing Tokens`) وصندوق الإرسال المعاملاتي (`Transactional Outbox`).
  - `telemetry.py` — تتبع `OpenTelemetry` الشجري بوسوم `gen_ai.*` ومحلل المسار الحرج ومعالج حجب البيانات الحساسة بحدود hex آمنة.
  - `security.py` — التتبع التلقائي للتلوث (`TaintedValue`) وفواصل `Spotlighting` بالرقم العشوائي وموزّع الصلاحيات الحتمي.
  - `budgets.py` — حاكم التكلفة ورموز التخزين المؤقت والاستدلال والكمون عبر `tiktoken`.
  - `graph.py` — رسم `LangGraph` (`StateGraph`) ثنائي الوضع (`httpx` حي أو شريط `respx` VCR).
  - `evaluator.py` — منصة التقييم الذهبي لعدد `6` حالات ثنائية اللغة وحساب `pass^3` و`p50`/`p95`.
  - `cli.py` — واجهة سطر الأوامر للتشغيل العرضي وبوابة التقييم.
- [`fixtures/`](fixtures/) — شريط `recorded_multi_agent_cassette.json` ومجموعة التقييم `golden_multi_agent_eval.jsonl`.

## التشغيل السريع وبوابة الاختبارات

```bash
# 1. تشغيل سيناريو الاستجابة للحوادث عبر شريط respx VCR (أو الحي عند ضبط OPENAI_API_KEY)
PYTHONDONTWRITEBYTECODE=1 python3 starter/multi_agent_system.py --offline

# 2. تشغيل بوابة التقييم الذهبي (6 حالات ثنائية اللغة)
PYTHONDONTWRITEBYTECODE=1 python3 starter/multi_agent_system.py --eval

# 3. تشغيل حزمة اختبارات القبول الكاملة (16 اختباراً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```
