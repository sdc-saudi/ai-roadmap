# حزمة البداية — `mcp_hitl_pkg` | مشروع المستوى المتوسط

حزمة `Python` معيارية متعددة الوحدات لمشروع **وكيل يدعم `MCP` مع بوابة موافقة بشرية دائمة (`MCP-Enabled Agent with Approval Step`)**، تجمع خادم `FastMCP` حقيقي يعمل كعملية فرعية عبر النقل القياسي `stdio`، وتثبيت بيان الأدوات ببصمة `SHA-256`، وكاشف تسميم الأدوات، وبوابة `HITL` دائمة فوق `SQLite` مرتبطة مباشرة بوسوم **`ToolAnnotations`** القياسية (`destructiveHint=True`).

## بنية الحزمة

- [`pyproject.toml`](pyproject.toml) — تعريف الحزمة وتبعياتها الفعلية (`mcp`، `pydantic`، `httpx`، `respx`).
- [`mcp_hitl_agent.py`](mcp_hitl_agent.py) — نقطة الدخول السريعة التي تستدعي [`mcp_hitl_pkg/cli.py`](mcp_hitl_pkg/cli.py).
- [`mcp_hitl_pkg/mcp_server.py`](mcp_hitl_pkg/mcp_server.py) — خادم `FastMCP` حقيقي عبر `stdio` يسجّل على `stderr` فقط، ويعرّف أدوات قراءة فقط (`readOnlyHint=True, destructiveHint=False`) وأدوات تشغيلية تدميرية (`destructiveHint=True`) بمخططات مسطحة وموارد `ops://policies/...` محمية ضد اجتياز المسار.
- [`mcp_hitl_pkg/security.py`](mcp_hitl_pkg/security.py) — تثبيت بيان الأدوات ببصمة `SHA-256` ضد هجمات سحب البساط (`Rug-Pull`)، وفحص تسميم الأدوات (`Tool Poisoning`)، وحجب الخصوصية بحدود hex آمنة، وتحويل المخططات التكراري لوضع `OpenAI strict: true`.
- [`mcp_hitl_pkg/hitl_gate.py`](mcp_hitl_pkg/hitl_gate.py) — بوابة `DurableMCPApprovalGate` فوق `SQLite` مع ربط المعاملات ببصمة `SHA-256` ضد `TOCTOU`، وانتهاء الصلاحية الرتيب (`Monotonic TTL`)، ومنع إعادة الاستخدام أحادي الاستخدام (`CONSUMED`)، والبقاء عبر إعادة التشغيل.
- [`mcp_hitl_pkg/provider.py`](mcp_hitl_pkg/provider.py) — عميل `httpx` ثنائي الوضع (`resolve_api_key` عبر أسرار Colab أو البيئة) وموجّه أشرطة `respx` VCR ومحوّل مخططات `MCP` إلى `OpenAI strict: true`.
- [`mcp_hitl_pkg/agent.py`](mcp_hitl_pkg/agent.py) — وكيل `MCPApprovalAgent` المتصل فعلياً عبر `stdio_client` و`ClientSession` ومشغّل التقييم الذهبي على [`fixtures/golden_mcp_eval.jsonl`](fixtures/golden_mcp_eval.jsonl).

## التشغيل السريع

```bash
# 1. تشغيل العرض المتكامل عبر خادم FastMCP الحقيقي وبوابة SQLite HITL
PYTHONDONTWRITEBYTECODE=1 python3 mcp_hitl_agent.py

# 2. تشغيل بوابة التقييم الذهبي لعدد 8 حالات ثنائية اللغة عبر stdio
PYTHONDONTWRITEBYTECODE=1 python3 mcp_hitl_agent.py --eval

# 3. تشغيل حزمة اختبارات القبول الكاملة (14 اختباراً) من مجلد المشروع
cd .. && PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

[العودة إلى صفحة المشروع](../README.md)
