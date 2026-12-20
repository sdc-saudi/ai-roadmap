# حزمة البداية — مساعد التذاكر المهيكل (`sdc-structured-assistant`)

حزمة `Python` معيارية جاهزة للتوسع لمشروع المستوى المبتدئ (`Level 1 Capstone`)، تدمج جميع طبقات المستوى الأول في بنية إنتاجية نظيفة تعمل بالوضعين الحي (`LIVE_API`) والحتمي (`OFFLINE_VCR_CASSETTE`).

## هيكل الحزمة

| الملف أو المجلد | المسؤولية الهندسية |
| :--- | :--- |
| [`pyproject.toml`](pyproject.toml) | تعريف الحزمة والاعتماديات الفعلية (`pydantic`، `tiktoken`، `httpx`، `tenacity`، `respx`) ونقطة التشغيل `sdc-assistant` |
| [`assistant_pkg/schemas.py`](assistant_pkg/schemas.py) | عقود `Pydantic v2` الصارمة (`extra="forbid"`، و`@model_validator` للتصعيد العاجل والأمني، ومصدّر `JSON Schema` الصارم) |
| [`assistant_pkg/tokenizer.py`](assistant_pkg/tokenizer.py) | عدّ الرموز الفعلي عبر `tiktoken` (`o200k_base`) وحارس ميزانية السياق، وحساب كلفة `Prompt Caching`، وحجب الأسرار قبل الإرسال |
| [`assistant_pkg/providers.py`](assistant_pkg/providers.py) | عميل `httpx` لواجهة `OpenAI Responses API` (يقرأ `google.colab.userdata` أو متغير البيئة) + شريط تسجيل `respx` للاختبار الحتمي |
| [`assistant_pkg/resilience.py`](assistant_pkg/resilience.py) | إعادة المحاولة عبر `tenacity` بالتراجع الأسي والتشويش العشوائي لأخطاء `429/503` فقط، وقاطع الدائرة ثلاثي الحالات (`CircuitBreaker`) |
| [`assistant_pkg/pipeline.py`](assistant_pkg/pipeline.py) | خط المعالجة المتكامل + حلقة إصلاح واحدة عند خطأ التحقق + بوابة التقييم الذهبي لعدد `15` حالة ثنائية اللغة |
| [`assistant_pkg/cli.py`](assistant_pkg/cli.py) | واجهة سطر الأوامر للتجربة السريعة (`--demo`) أو تشغيل بوابة التقييم (`--eval`) أو الوضع الحي (`--live`) |
| [`fixtures/golden_cases.jsonl`](fixtures/golden_cases.jsonl) | `15` حالة تقييم ذهبية ثنائية اللغة (عربي، إنجليزي، ومختلط، بما فيها حالتا رفض لحقن الأوامر) |
| [`fixtures/recorded_cassette.json`](fixtures/recorded_cassette.json) | شريط استجابات `HTTP` مسجّل بصيغة `OpenAI Responses API` للاستخدام الحصري في اختبارات `CI` والتجربة المجانية |

## أوامر التشغيل والاختبار

من داخل مجلد المشروع (`project-ai-assistant-structured-output`):

```bash
# تشغيل العرض السريع بالوضع الحتمي المسجل (VCR Cassette)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m assistant_pkg.cli

# تشغيل بوابة التقييم الذهبي على 15 حالة ثنائية اللغة
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m assistant_pkg.cli --eval --min-pass-rate 0.90

# تشغيل الوضع الحي عند توفر مفتاح OpenAI
OPENAI_API_KEY="sk-..." PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=starter python3 -m assistant_pkg.cli --live

# تشغيل حزمة اختبارات قبول المشروع الكاملة
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_capstone.py
```

[العودة إلى صفحة المشروع](../README.md)
