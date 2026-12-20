# حزمة البداية — خدمة RAG متعددة الوسائط مع حزمة التقييم والأمان (`sdc-multimodal-rag-eval`)

حزمة `Python` معيارية إنتاجية لمشروع المستوى المتقدم (`Level 3 Capstone`) تجمع بين `FastAPI` و`PyMuPDF` و`Pillow` و`QdrantClient` و`BM25Okapi` و`OpenTelemetry SDK` و`Pydantic v2`، وتعمل بالوضعين الحي (`MODE=LIVE_API`) والحتمي (`MODE=OFFLINE_VCR_CASSETTE`) عبر `respx`.

## هيكل الحزمة

| الملف أو المجلد | المسؤولية الهندسية |
| :--- | :--- |
| [`pyproject.toml`](pyproject.toml) | تعريف الحزمة والاعتماديات الفعلية (`fastapi`، `pydantic`، `qdrant-client`، `rank-bm25`، `pillow`، `pymupdf`، `opentelemetry-sdk`، `httpx`، `respx`، `numpy`) ونقطة التشغيل `sdc-multimodal-rag` |
| [`multimodal_rag_pkg/schemas.py`](multimodal_rag_pkg/schemas.py) | عقود `Pydantic v2` الصارمة (`extra="forbid"`) ومولّد مخطط `OpenAI strict: true` العودي الخالي من مفاتيح `default` |
| [`multimodal_rag_pkg/ingestion.py`](multimodal_rag_pkg/ingestion.py) | استيعاب الوسائط الثنائية الحقيقية عبر `Pillow` و`PyMuPDF`: فحص توقيع الملف الثنائي، ورفض تزوير الامتدادات، وحساب مربعات الرؤية `512x512`، وتوجيه ملفات PDF الرقمية مقابل الممسوحة ضوئياً |
| [`multimodal_rag_pkg/retriever.py`](multimodal_rag_pkg/retriever.py) | الاسترجاع الهجين المعزول بالصلاحيات (`QdrantClient(":memory:")` بترشيح مسبق على `tenant_id` و`allowed_roles` و`clearance_level` + `BM25Okapi` عربي + `RRF` + إعادة الترتيب) |
| [`multimodal_rag_pkg/cache.py`](multimodal_rag_pkg/cache.py) | الكاش الدلالي المعزول بالمستأجر والدور (`Exact SHA-256` + `Qdrant >= 0.92` + `TTL`) مع حارس منع تسميم الكاش (`PII` والامتناع والثقة المنخفضة والبيانات اللحظية) |
| [`multimodal_rag_pkg/security.py`](multimodal_rag_pkg/security.py) | حارس الحقن المباشر، والتأطير بالرمز العشوائي (`Nonce Spotlighting`) مع تهريب الفواصل، وحجر الحقن غير المباشر (`strip`/`reject`)، وحارس المخرجات والأدوات |
| [`multimodal_rag_pkg/telemetry.py`](multimodal_rag_pkg/telemetry.py) | `opentelemetry-sdk` `TracerProvider` حقيقي مع `PIISecretRedactingSpanProcessor` لتنقيح الأسرار وبيانات `PDPL` قبل التصدير إلى `InMemory` و`JSONL` |
| [`multimodal_rag_pkg/provider.py`](multimodal_rag_pkg/provider.py) | عميل `httpx.AsyncClient` الثنائي الوضع وموجّه النماذج (`gpt-4.1-mini` مقابل `gpt-4.1`) مع `respx` VCR |
| [`multimodal_rag_pkg/app.py`](multimodal_rag_pkg/app.py) | خدمة `FastAPI` مع دورة حياة `lifespan` ومساري `GET /health` و`POST /v1/query` |
| [`multimodal_rag_pkg/evaluator.py`](multimodal_rag_pkg/evaluator.py) | حزمة التقييم الذهبي (`10` حالات) وحزمة الفريق الأحمر (`8` هجمات تسريب وحقن) عبر `httpx.ASGITransport` |
| [`multimodal_rag_pkg/cli.py`](multimodal_rag_pkg/cli.py) | واجهة سطر الأوامر للتشغيل التوضيحي والتقييم الذهبي واختبار الفريق الأحمر |
| [`fixtures/`](fixtures/) | ملفات ثنائية حقيقية (`architecture_diagram.png` و`riyadh_sla_digital.pdf` و`jeddah_contract_scanned.pdf`) وملفات البيانات والتقييم (`JSON`/`JSONL`) |

## أوامر التشغيل والتحقق

من داخل مجلد المشروع (`project-multimodal-rag-eval-suite`):

```bash
# 1. تشغيل العرض التوضيحي وبوابة التقييم الذهبي بالوضع الحتمي (VCR Cassette)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m multimodal_rag_pkg.cli

# 2. تشغيل بوابتي التقييم الذهبي والفريق الأحمر بالكامل عبر FastAPI ASGI
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m multimodal_rag_pkg.cli --eval

# 3. تشغيل حزمة اختبارات قبول المشروع الكاملة
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

[العودة إلى صفحة المشروع](../README.md)
