# حزمة البداية — خدمة الذكاء الاصطناعي الإنتاجية مع المراقبة (`starter/`)

تمثّل هذه الحزمة خدمة ذكاء اصطناعي إنتاجية معيارية متعددة الملفات داخل [`prod_ai_pkg/`](prod_ai_pkg/) تجمع جميع قدرات المستوى المحترف:

- [`app.py`](app.py) — نقطة دخول خفيفة تعيد تصدير `create_app` و`app` لتشغيل `Uvicorn` أو الاستدعاء البرمجي المباشر.
- [`prod_ai_pkg/schemas.py`](prod_ai_pkg/schemas.py) — عقود `Pydantic v2` (`extra="forbid"`) ومولّد مخطط `OpenAI strict: true` العودي (`to_openai_strict_schema`).
- [`prod_ai_pkg/retriever.py`](prod_ai_pkg/retriever.py) — استرجاع هجين عبر `QdrantClient(":memory:")` مع ترشيح مسبق للصلاحيات (`tenant_id` و`roles` و`clearance_level`) و`BM25Okapi` عربي ودمج `RRF`.
- [`prod_ai_pkg/security.py`](prod_ai_pkg/security.py) — حارس الحقن المباشر، وتأطير `Nonce Spotlighting`، وحجر الحقن غير المباشر، وتنقيح `PDPL` والمفاتيح ذات الشرطات (`sk-`، `sk-proj-`، `sk-ant-`، `ghp_`، `hf_`).
- [`prod_ai_pkg/rate_limit.py`](prod_ai_pkg/rate_limit.py) — محدد معدل مزدوج `RPM + TPM` عبر `tiktoken` (`HTTP 429`) وقاطع حمل متزامن عبر `asyncio.Semaphore` (`HTTP 503`).
- [`prod_ai_pkg/gateway.py`](prod_ai_pkg/gateway.py) — بوابة `httpx + respx` ثنائية الوضع (`LIVE_API` مقابل `OFFLINE_VCR_CASSETTE`) مع تحويل احتياطي تلقائي وقاطع ميزانية لكل مستأجر (`80% / 90% / 100%`).
- [`prod_ai_pkg/telemetry.py`](prod_ai_pkg/telemetry.py) — تتبع `opentelemetry-sdk` مع معالج تنقيح `PIISecretRedactingSpanProcessor` ومُصدّر `JSONL`.
- [`prod_ai_pkg/incident.py`](prod_ai_pkg/incident.py) — كاشف `SLO` متعدد النوافذ (`Burn Rate`) وحوادث `SEV1/SEV2` والتراجع الحتمي وتصدير حالات التراجع المنقّحة.
- [`Dockerfile`](Dockerfile) و[`.dockerignore`](.dockerignore) و[`ai-prod-ci.reference.yml`](ai-prod-ci.reference.yml) و[`runbook_template.md`](runbook_template.md).

## التشغيل والتحقق المحلي السريع

```bash
# 1. تشغيل فحص عقود الحاوية وCI وبوابة التقييم الذهبي والفريق الأحمر (من مجلد المشروع)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m prod_ai_pkg.cli

# 2. تشغيل حزمة اختبارات قبول المشروع الكاملة
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py

# 3. بناء وتشغيل حاوية الإنتاج متعددة المراحل عبر Docker (اختياري محلياً)
docker build -f starter/Dockerfile -t sdc-prod-ai-service:local starter/
docker run --rm -p 8000:8000 sdc-prod-ai-service:local
```

[العودة إلى صفحة المشروع الختامي](../README.md)
