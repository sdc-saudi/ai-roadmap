# حزمة البداية — مشروع تخرّج المستوى المحترف (`Governed Production Agent Platform`)

توفر هذه الحزمة منصة وكيل إنتاجية معيارية كاملة داخل [`governed_agent_pkg/`](governed_agent_pkg/) مع نقطة دخول رقيقة في [`governed_agent_service.py`](governed_agent_service.py) وحاوية متعددة المراحل في [`Dockerfile`](Dockerfile) وخط تكامل مستمر مرجعي في [`agent-prod-ci.reference.yml`](agent-prod-ci.reference.yml).

## بنية الحزمة

| الملف أو الوحدة | المسؤولية الهندسية |
| :--- | :--- |
| [`governed_agent_pkg/mcp_server.py`](governed_agent_pkg/mcp_server.py) | خادم `FastMCP` حقيقي عبر `stdio` بمعاملات مسطّحة ووسوم `ToolAnnotations` ومورد `ops://policies/governance` |
| [`governed_agent_pkg/security.py`](governed_agent_pkg/security.py) | تتبع التلوث وفواصل `Spotlighting` وتثبيت `SHA-256` لخادم `MCP` وكشف تسميم الأدوات وتنقيح `PDPL` الآمن للست عشري وصد `SSRF` وسجن المسارات |
| [`governed_agent_pkg/resilience.py`](governed_agent_pkg/resilience.py) | قاطع دائرة `CircuitBreaker` بساعة رتيبة قابلة للحقن وعزل تزامن `DependencyBulkhead` وإعادة محاولة `tenacity` بخطاف انتظار قابل للحقن |
| [`governed_agent_pkg/hitl_killswitch.py`](governed_agent_pkg/hitl_killswitch.py) | بوابة موافقات `SQLite WAL HITL` بربط `SHA-256 TOCTOU` ومهلة `TTL` ومفتاح إيقاف دائم (`NORMAL` / `DEGRADED_READ_ONLY` / `FULL_HALT`) |
| [`governed_agent_pkg/audit_telemetry.py`](governed_agent_pkg/audit_telemetry.py) | تتبع `OpenTelemetry` (`gen_ai.*`) مع تنقيح مسبق وسجل `.jsonl` موقّع بخوارزمية `HMAC-SHA256` مع تدوير `key_id` وكشف التلاعب والحذف والاقتطاع |
| [`governed_agent_pkg/provider.py`](governed_agent_pkg/provider.py) | مزوّد `httpx` + `respx VCR` ثنائي الوضع بمخطط `OpenAI strict: true` التكراري وعدّاد `tiktoken` (`o200k_base`) |
| [`governed_agent_pkg/agent.py`](governed_agent_pkg/agent.py) و[`app.py`](governed_agent_pkg/app.py) و[`cli.py`](governed_agent_pkg/cli.py) | المنسّق الإنتاجي وخدمة `FastAPI` (`lifespan` و`6` نقاط نهاية) وأداة سطر الأوامر (`--offline` و`--redteam` و`--check-contracts`) |

## أوامر التشغيل والتحقق السريع

```bash
# 1. تشغيل العرض المتكامل فوق FastAPI وFastMCP stdio (شريط respx VCR)
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --offline

# 2. تشغيل بوابة الاختبار الأحمر (Red-Team: Prompt Injection + SSRF + Jail Escape + MCP Poisoning)
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --redteam

# 3. التحقق من عقود Dockerfile و.dockerignore وملف CI YAML عبر PyYAML
PYTHONDONTWRITEBYTECODE=1 python3 starter/governed_agent_service.py --check-contracts

# 4. تشغيل كامل حزمة اختبارات القبول (17 اختباراً حتمياً دون أي انتظار فعلي)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

## بناء الحاوية الإنتاجية

```bash
docker build -t sdc-governed-agent:latest starter/
docker run --rm -p 8000:8000 sdc-governed-agent:latest
```
